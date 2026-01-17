from PIL import Image
import sys

input_path = sys.argv[1]
output_path = sys.argv[2]
max_width, max_height = int(sys.argv[3]), int(sys.argv[4])

img = Image.open(input_path)
img = img.resize((max_width, max_height), Image.ANTIALIAS)
img.save(output_path)
