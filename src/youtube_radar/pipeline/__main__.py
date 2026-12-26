"""``python -m youtube_radar.pipeline`` entry point.

Forwards to :func:`youtube_radar.pipeline.runner.main`.
"""

from youtube_radar.pipeline.runner import main

if __name__ == "__main__":
    main()
