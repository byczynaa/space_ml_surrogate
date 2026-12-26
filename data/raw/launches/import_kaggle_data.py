import kagglehub
import os

DIR = "/Users/eliocairoli/space_ml_surrogate/data/raw/launches"

os.chdir(DIR)


path = kagglehub.dataset_download("heyrobin/space-x-launches-falcon9-and-falcon-heavy", output_dir=DIR + "/heyrobin/space-x-launches-falcon9-and-falcon-heavy")

print("Path to dataset files:", path)