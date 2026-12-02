"""Example protocol verification only: never loads detection models."""
import concurrent.futures
import json
import mmap
import os
import sys
import threading
import time

lock = threading.Lock()
trace_path = os.environ["HOST_WORKFLOW_TEST_TRACE"]
two_d_done = {}


def piece_done(board, piece):
    with lock:
        return two_d_done.setdefault((board, piece), threading.Event())


def trace(request, event):
    with lock, open(trace_path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(board=request.get("board_id"), piece=request.get("piece_id"),
            cmd=request["cmd"], event=event, time=time.perf_counter())) + "\n")


def run(request):
    trace(request, "received")
    cmd = request["cmd"]
    board = request.get("board_id", "")
    piece = request.get("piece_id")
    reply = dict(ok=True, cmd=cmd, request_id=request["request_id"], board_id=board, piece_id=piece)
    try:
        if cmd == "detect_2d_piece":
            # The final 2D deliberately outlasts the fixed 1000 ms pause.
            time.sleep(1.6 if piece == 10 else .45)
            if board == "fail2d" and piece == 1:
                reply.update(ok=False, error="synthetic_2d_failure")
            else:
                reply["results_2d"] = dict(is_ok=board != "ng")
        elif cmd == "detect_3d_piece":
            # Model backend readiness: submitting 3D need not wait for all 2D,
            # but computing it must wait for the matching submitted 2D.
            if not piece_done(board, piece).wait(10):
                raise RuntimeError("matching 2D did not complete")
            trace(request, "compute_started")
            width, height = request["image_width"], request["image_height"]
            assert request["data_size"] == width * height * 2
            with mmap.mmap(-1, request["data_size"], tagname=request["shm_name"], access=mmap.ACCESS_READ) as mapping:
                assert len(mapping.read()) == request["data_size"]
            assert request["pitch_correction"]["applied"] is True
            time.sleep(.35)
            if board == "fail3d" and piece == 1:
                reply.update(ok=False, error="synthetic_3d_failure")
            else:
                reply["results_piece"] = dict(piece_id=piece, is_ok=board != "ng")
        trace(request, "finished")
    except Exception as error:
        reply.update(ok=False, error=str(error))
        trace(request, "failed")
    finally:
        if cmd == "detect_2d_piece":
            piece_done(board, piece).set()
    with lock:
        print(json.dumps(reply), flush=True)


with concurrent.futures.ThreadPoolExecutor(20) as pool:
    for line in sys.stdin:
        request = json.loads(line)
        pool.submit(run, request)
        if request["cmd"] == "release":
            break
