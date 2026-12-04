"""Run the unmodified page-dewarp package with its default image processing."""
import sys
from pathlib import Path

root = Path(__file__).parent
sys.path[:0] = [str(root/'deps'), str(root/'page-dewarp/src')]
from page_dewarp.image import WarpedImage
from page_dewarp.options import Config

image = Path(sys.argv[1])
config = Config(OUTPUT_DIR=str(image.parent/'page_dewarp'), OUTPUT_FORMAT='png', OUTPUT_JSON=1)
result = WarpedImage(image, config=config)
print('OUTPUT:', result.outfile if result.written else 'NO_OUTPUT', flush=True)
