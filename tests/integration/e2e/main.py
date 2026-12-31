"""End-to-end test: streams audio and video through the server to every service, as the phone
app does. It starts a session, records and uploads the inputs in real time, and stops the
session once everything is uploaded.

It checks nothing about what the services make of the session yet: look at sessions/<id>/ and
the services' logs. It fails (exit code 1) only if it couldn't stream: the server can't be
reached or refuses the session, or a recording, an upload or the stop fails.

Needs the stack running, each model service "waiting for a session" (README, "Testing the live
stack"):

    docker compose run --rm e2e_test

Run it only while no real session is in progress: starting a session ends the one that is
active. The services may still be working on the session when the test ends.

The inputs are media already encoded as the app encodes it, by default the server test's
(tests/integration/server/main.py says how to make them). They are replayed without
re-encoding, so the test takes as long as the longer of the two.

Output goes to a log file (testlog.py), with ffmpeg's. Only the standard library and ffmpeg are
used.
"""

import argparse
import shlex
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Union

INTEGRATION = Path(__file__).resolve().parent.parent
SERVER_TEST = INTEGRATION / "server"
sys.path.insert(0, str(INTEGRATION))
sys.path.insert(0, str(SERVER_TEST))  # client.py
import testlog  # noqa: E402
from harness import require_file  # noqa: E402
from testlog import fail, log  # noqa: E402
from client import AudioUploader, ServerClient, VideoUploader, audio_copy_cmd, video_copy_cmd  # noqa: E402

AUDIO = SERVER_TEST / "inputs" / "audio.aac"
VIDEO = SERVER_TEST / "inputs" / "video.mp4"


def record(cmd: list[str], what: str) -> subprocess.Popen[bytes]:
    log.info("recording %s: %s", what, shlex.join(cmd))
    return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stderr=testlog.stream())


def stream(args: argparse.Namespace, audio_url: str, video_url: str, max_audio_bytes: int, work_dir: Path) -> list[str]:
    """Records the inputs to work_dir in real time and uploads them as they are recorded, audio
    and video at once; returns what went wrong, if anything. Ctrl-C ends the recordings early:
    what was recorded is still uploaded."""
    aac, chunks_dir = work_dir / "audio.aac", work_dir / "video"
    chunks_dir.mkdir()
    aac.touch()  # the uploader may look before ffmpeg has made it
    errors: list[str] = []

    def follow(uploader: Union[AudioUploader, VideoUploader], recorder: subprocess.Popen[bytes], what: str) -> None:
        try:
            received = uploader.follow(lambda: recorder.poll() is None, args.upload_interval)
            log.info("%s uploaded: the server holds %d %s", what, received, "bytes" if what == "audio" else "chunks")
        except Exception as exc:
            errors.append(f"uploading the {what} failed: {exc}")

    recorders = {"audio": record(audio_copy_cmd(args.ffmpeg, args.audio_file, aac), "audio"),
                 "video": record(video_copy_cmd(args.ffmpeg, args.video_file, chunks_dir, args.chunk_seconds), "video")}
    uploaders = {"audio": AudioUploader(audio_url, aac, max_bytes=max_audio_bytes),
                 "video": VideoUploader(video_url, chunks_dir)}
    threads = [threading.Thread(target=follow, args=(uploaders[what], recorders[what], what)) for what in recorders]
    for thread in threads:
        thread.start()
    try:
        for thread in threads:
            thread.join()
    except KeyboardInterrupt:
        errors.append("interrupted")
        for recorder in recorders.values():
            recorder.terminate()
        for thread in threads:
            thread.join()
    errors += [f"recording the {what} failed: ffmpeg exited with {recorder.returncode}"
               for what, recorder in recorders.items() if recorder.wait() != 0]
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="server address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="server port (default: 8000)")
    parser.add_argument("--audio-file", type=Path, default=AUDIO,
                        help=f"AAC (ADTS) to stream, as the app records (default: {AUDIO})")
    parser.add_argument("--video-file", type=Path, default=VIDEO,
                        help=f"H.264 video to stream in chunks, with a keyframe every --chunk-seconds (default: {VIDEO})")
    parser.add_argument("--upload-interval", type=float, default=2.0,
                        help="seconds between uploads while recording (default: 2)")
    parser.add_argument("--chunk-seconds", type=float, default=2.0,
                        help="seconds of video in each MP4 chunk: the input's keyframe interval (default: 2)")
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="seconds to wait for the server to start or stop the session (default: 60)")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg binary to record with (default: ffmpeg)")
    testlog.add_args(parser)
    args = parser.parse_args()
    testlog.setup("e2e", args.test_log_dir)
    require_file(args.audio_file)
    require_file(args.video_file)

    client = ServerClient(f"http://{args.host}:{args.port}", args.timeout)
    try:
        status, reply = client.start_session()
    except OSError as exc:
        fail(f"could not reach the server at {client.base_url}: {exc}")
    if status != 201:
        fail(f"could not start a session: {status} {reply}")
    session_id = reply["session_id"]

    errors: list[str] = []
    try:
        with tempfile.TemporaryDirectory(prefix="e2e_test-") as work_dir:
            errors = stream(args, reply["audio_upload_url"], reply["video_upload_url"], reply["max_audio_bytes"],
                            Path(work_dir))
    finally:
        # Whatever happened, so the services aren't left waiting for the rest of the session.
        try:
            status, reply = client.stop_session(session_id)
            if status != 200:
                errors.append(f"could not stop the session: {status} {reply}")
        except OSError as exc:
            errors.append(f"could not stop the session: {exc}")

    if errors:
        fail(f"session {session_id}: {'; '.join(errors)}")
    log.info("streamed session %s", session_id)


if __name__ == "__main__":
    main()
