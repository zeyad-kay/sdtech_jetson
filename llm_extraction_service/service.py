import json
from pathlib import Path
from typing import Optional

from common.io import write_json
from common.log import get_logger
from common.service import WorkerService
from llm_extraction_service.config import Config
from llm_extraction_service.model import QwenExtractor
from llm_extraction_service.reader import SegmentReader

log = get_logger(__name__)


class LLMExtractionService(WorkerService):
    """Keeps each session's ePCR up to date as its transcript is recorded.

    Works through the sessions the server creates (see WorkerService), in its steps:

    reader   a SegmentReader: the next new segment of <session>/transcript/segments.json,
             which the ASR service rewrites (atomically, closed segments only) as the session goes on.
    predict  QwenExtractor.predict(segment): the segment can add a record to each
             category of the ePCR.
    save     rewrites <session>/extractions/<category>.json, one file per category
             (medications, interventions, ...) holding that category's records so far,
             [{"segment", "extractions": [...]}, ...], writes the current state of each
             medication administration to extractions/medication_administrations.json,
             each demographic's value by majority of its statements, with their agreement, to
             extractions/aggregate_demographics.json (schema.merge_demographics), the
             mechanism of injury as a whole to extractions/aggregate_mechanism_of_injury.json
             (schema.merge_mechanism), the medical history with each item once to
             extractions/aggregate_medical_history.json (schema.merge_medical_history), and
             sets extractions/progress.json to {"segment", "start", "end"} of the segment.
    cleanup  (the base's) stops the model and writes extractions/extractions.done ({"status":
             "ok", "failed" or "abandoned"}), which marks the files final, even if the session
             failed (its output marker).

    A session.json with "extraction_categories" (a list of category names) limits the session to
    those categories: the others are never prompted and their files stay empty. The evaluation
    uses it to rerun only some categories (artifacts/eval_dataset/run_llm_eval.sh --categories).

    A session an earlier run left unfinished (it crashed, or was shut down) carries on after
    the segment progress.json names, from the records in the category files (resume()).

    The session ends once the ASR service marks segments.json complete
    (segments.json.done) and its last segment is extracted, or once nothing in the
    session has changed for abandon_timeout seconds without that marker ("abandoned").
    """

    def __init__(self, config: Config):
        super().__init__("llm_extraction_service", config.sessions_dir, config.poll_interval, log,
                         status_path=config.status_path, max_session_age=config.max_session_age,
                         abandon_timeout=config.abandon_timeout, benchmark_dir=config.benchmark_dir)
        self.config = config
        # The current session's state, set by resume() and setup().
        self._extractions_dir: Optional[Path] = None
        self._resumed_segment = 0  # the last segment an earlier run extracted; 0 if none
        self._resumed: Optional[dict[str, list]] = None  # the records it extracted, {category: records}

    def load_model(self) -> QwenExtractor:
        cfg = self.config
        extractor = QwenExtractor(
            model_id=cfg.extract_model,
            prompt_path=str(Path(cfg.prompts_dir) / "separated"),
            link=cfg.link,
            index_dir=str(Path(cfg.llm_dir) / "terminology" / "index"),
        )
        log.info("model ready: %s (%s)", type(extractor).__name__, extractor.model_id)
        return extractor

    def output_path(self, session_dir: Path) -> Path:
        # Stands for the files in extractions/ together: its marker is extractions/extractions.done.
        return session_dir / "extractions" / "extractions"

    def resume(self, session_dir: Path) -> None:
        """Reads the segment an earlier run extracted last (progress.json) and the records in the
        category files, which it wrote before progress.json; nothing if there is no progress.json."""
        self._resumed_segment, self._resumed = 0, None
        out = session_dir / "extractions"
        try:
            progress = json.loads((out / "progress.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        segment = progress["segment"]
        records = {}
        for c in self._model.CATEGORIES:
            try:
                records[c] = json.loads((out / f"{c}.json").read_text(encoding="utf-8"))
            except FileNotFoundError:
                records[c] = []
        self._resumed_segment, self._resumed = segment, records
        log.info("resuming after segment %s", segment)

    def open_reader(self, session_dir: Path) -> SegmentReader:
        return SegmentReader(session_dir / "transcript" / "segments.json", after=self._resumed_segment)

    def setup(self, session_dir: Path) -> None:
        self._extractions_dir = session_dir / "extractions"
        log.info("following %s, writing %s/<category>.json",
                 session_dir / "transcript" / "segments.json", self._extractions_dir)
        categories = self.session_categories(session_dir)
        if categories is not None:
            log.info("extracting only %s", ", ".join(categories))
        self._model.start(categories=categories, extractions=self._resumed)

    @staticmethod
    def session_categories(session_dir: Path) -> Optional[list[str]]:
        """The categories session.json limits the session to ("extraction_categories"); None for
        every category. Raises ValueError if it is not a list of names (model.start() checks
        the names)."""
        try:
            info = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return None
        categories = info.get("extraction_categories") if isinstance(info, dict) else None
        if categories is None:
            return None
        if not (isinstance(categories, list) and all(isinstance(c, str) for c in categories)):
            raise ValueError(f"session.json: extraction_categories must be a list of names, got {categories!r}")
        return categories

    def save(self, segment: dict, record: dict) -> None:
        out = self._extractions_dir
        assert out is not None  # set by setup()
        for c in self._model.CATEGORIES:
            write_json(out / f"{c}.json", record[c])
        write_json(out / "medication_administrations.json", record["medication_administrations"])
        write_json(out / "aggregate_demographics.json", record["aggregate_demographics"])
        write_json(out / "aggregate_mechanism_of_injury.json", record["aggregate_mechanism_of_injury"])
        write_json(out / "aggregate_medical_history.json", record["aggregate_medical_history"])
        # Written last, so it never names a segment the category files don't hold yet.
        write_json(out / "progress.json", {k: record[k] for k in ("segment", "start", "end")})
        log.debug("extracted segment %s", record["segment"])
