"""Decode LeRobot video shards and verify the episode offsets and PTS."""

from collections import defaultdict

CAMERAS = ("observation.images.wrist", "observation.images.front")


def verify_videos(dataset, width: int, height: int, *, camera_keys=CAMERAS) -> dict:
    import av

    report = {}
    for key in camera_keys:
        shards = defaultdict(list)
        for episode in dataset.meta.episodes:
            index = episode["episode_index"]
            shards[dataset.meta.get_video_file_path(index, key)].append(episode)
        total = 0
        max_error = 0.0
        for path, rows in shards.items():
            start_key, end_key = f"videos/{key}/from_timestamp", f"videos/{key}/to_timestamp"
            rows.sort(key=lambda row: row[start_key])
            expected = sum(row["length"] for row in rows)
            video_index = 0
            for row in rows:
                if (abs(row[start_key] - video_index / dataset.fps) > 0.001
                        or abs(row[end_key] - (video_index + row["length"]) / dataset.fps) > 0.001):
                    raise ValueError(f"{path}: incorrect episode video offset {row['episode_index']}")
                video_index += row["length"]
            with av.open(str(dataset.root / path)) as container:
                stream = container.streams.video[0]
                if (stream.width, stream.height, stream.average_rate) != (width, height, dataset.fps):
                    raise ValueError(f"{path}: unexpected camera stream geometry or frame rate")
                index = 0
                for frame in container.decode(video=0):
                    error = abs(frame.time - index / dataset.fps)
                    max_error = max(max_error, error)
                    index += 1
                if index != expected:
                    raise ValueError(f"{path}: decoded {index}, expected {expected} frames")
            total += expected
        if max_error > 0.001 or total != len(dataset):
            raise ValueError(f"{key}: video frame/time mismatch")
        report[key] = {"decoded_frames": total, "shards": len(shards), "max_pts_error_s": max_error}
    return report
