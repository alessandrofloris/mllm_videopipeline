import cv2 as cv
from pathlib import Path
import sys

def extract_frames(video_path, extraction_mode="sec", extraction_mode_n=1):

    # Extract video name and dataset folder name from the path
    video_name = Path(video_path).stem
    video_dataset = Path(video_path).parent.name

    cap = cv.VideoCapture(video_path)

    if not cap.isOpened():
        sys.exit("Error: Cannot open video.")

    # Get video properties
    fps = cap.get(cv.CAP_PROP_FPS)
    frame_count = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps  # in seconds

    # Determine frame extraction interval (in milliseconds)
    if extraction_mode == "sec":
        if extraction_mode_n > duration:
            print(f"Warning: requested interval {extraction_mode_n}s > video duration {duration:.2f}s. Only 1 frame will be extracted.")
            time = duration * 1000  # only one frame at the end
        else:
            time = extraction_mode_n * 1000  # convert seconds to milliseconds

    elif extraction_mode == "n":
        if extraction_mode_n > frame_count:
            print(f"Warning: requested {extraction_mode_n} frames > total frames in video ({frame_count}). Adjusting to {frame_count}.")
            extraction_mode_n = frame_count
        time = (duration / extraction_mode_n) * 1000  # in milliseconds

    elif extraction_mode == "all":
        time = None  # will extract every frame

    else:
        sys.exit("Error: Invalid extraction mode. Use 'all', 'sec', or 'n'.")

    # Prepare output directory
    if extraction_mode == "all":
        output_path = Path(f"experiments/{video_dataset}/{video_name}/frames_raw_all/frames")
    else:
        output_path = Path(f"experiments/{video_dataset}/{video_name}/frames_raw_{extraction_mode}_{extraction_mode_n}/frames")

    output_path.mkdir(parents=True, exist_ok=True)

    idx = 1
    offset = 0

    while True:
        if extraction_mode != "all":
            cap.set(cv.CAP_PROP_POS_MSEC, offset * time)

        ret, frame = cap.read()
        if not ret:
            print("End of the video, exiting frame extraction...")
            break

        cv.imwrite(str(output_path / f"frame_{idx}.jpg"), frame)
        idx += 1
        offset += 1

        if extraction_mode == "n" and idx > extraction_mode_n:
            break

    cap.release()
    cv.destroyAllWindows()

    return output_path
