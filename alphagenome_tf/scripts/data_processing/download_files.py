"""Download hg38 reference assets and ENCODE TF ChIP-seq BigWig files."""

import argparse
from datetime import datetime
from functools import partial
import gzip
from multiprocessing import Pool, cpu_count
from pathlib import Path
import shutil

import pandas as pd
import requests

from alphagenome_tf.constants import DATA_PATH, METADATA_PATH


def download_file(
    url: str,
    folder: Path,
    dest: Path = None,
) -> Path:
  """Download a file, optionally to a specific destination path."""
  folder.mkdir(parents=True, exist_ok=True)

  with requests.get(url, stream=True) as resp:
    resp.raise_for_status()

    if dest is None:
      dest = folder / Path(url).name

    with dest.open('wb') as file:
      for chunk in resp.iter_content(chunk_size=65536):
        if chunk:
          file.write(chunk)
  return dest


def download_tf_file(info: tuple[str, str], folder: Path) -> Path:
  """Download a TF fold-change file based on metadata."""
  target, url = info
  return download_file(url, folder / target)


def download_hg38() -> Path:
  """Download the hg38 genome fasta file."""
  url = 'http://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz'
  return download_file(url, DATA_PATH)


def download_exclusion_list() -> Path:
  """Download the ENCODE exclusion list for hg38."""
  url = 'https://www.encodeproject.org/files/ENCFF356LFX/@@download/ENCFF356LFX.bed.gz'
  dest = DATA_PATH / 'encode_exclusion_list.bed.gz'
  download_file(url, DATA_PATH, dest)
  return dest


def download_repeatmasker_list() -> Path:
  """Download the RepeatMasker list for hg38."""
  url = 'http://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/rmsk.txt.gz'
  dest = DATA_PATH / 'hg38_rmsk.txt.gz'
  download_file(url, DATA_PATH, dest)
  return dest


def download_mappability_list() -> Path:
  """Download the Umap mappability list for hg38."""
  url = 'https://storage.googleapis.com/basenji_barnyard2/umap_k36_t10_l32_hg38.bed'
  return download_file(url, DATA_PATH)


def download_unified_exclusion_list() -> Path:
  """Combine exclusion lists into a single file."""
  import pybedtools

  exclusion_bed = download_exclusion_list()
  repeatmasker_bed = download_repeatmasker_list()

  encode_bed = pybedtools.BedTool(exclusion_bed)
  rmsk_df = pd.read_csv(
      repeatmasker_bed, sep='\t', compression='gzip', header=None
  )
  rmsk_bed_df = rmsk_df.iloc[:, [5, 6, 7, 10, 11, 12]].copy()
  rmsk_bed_df.columns = ['chrom', 'start', 'end', 'name', 'class', 'family']
  rmsk_bed_df = rmsk_bed_df[rmsk_bed_df['class'] == 'Satellite']
  rmsk_bed_path = DATA_PATH / 'hg38_rmsk.bed'
  rmsk_bed_df.to_csv(rmsk_bed_path, sep='\t', header=False, index=False)
  rmsk_bed = pybedtools.BedTool(rmsk_bed_path)

  combined_path = DATA_PATH / 'combined_exclusion_list.bed'
  combined = encode_bed.cat(rmsk_bed, postmerge=False)
  combined = combined.sort().merge()
  combined.saveas(combined_path)
  return combined_path


def download_main_dataset(num_workers: int | None = None) -> None:
  """Run the reference and BigWig download workflow."""
  worker_count = num_workers if num_workers is not None else cpu_count()
  if worker_count <= 0:
    raise ValueError('num_workers must be positive')
  print(f'Using {worker_count} download workers')
  print('Downloading reference genome...')
  hg38_path = download_hg38()
  with gzip.open(hg38_path, 'rb') as f_in:
    with open(hg38_path.with_suffix(''), 'wb') as f_out:
      shutil.copyfileobj(f_in, f_out)

  print('Downloading exclusion lists...')
  download_exclusion_list()
  download_mappability_list()
  for cell_type in ['hepg2', 'k562']:
    print(f'Downloading files for cell type {cell_type}...')
    urls = pd.read_csv(METADATA_PATH / f'encode_{cell_type}_urls.csv')
    tf_info = list(
        urls[['target', 'download_url']].itertuples(index=False, name=None)
    )
    download_fn = partial(download_tf_file, folder=DATA_PATH / cell_type)
    with Pool(worker_count) as pool:
      pool.map(download_fn, tf_info)
    print(f'Finished downloading files for cell type {cell_type}')

  print('Done processing files.')


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      '--num-workers',
      type=int,
      default=None,
      help='Number of parallel download workers (default: all visible CPUs).',
  )
  args = parser.parse_args()
  print(datetime.now())
  download_main_dataset(num_workers=args.num_workers)
