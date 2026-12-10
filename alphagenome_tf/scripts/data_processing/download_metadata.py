"""Pull download URLs for ENCODE TF ChIP-seq fold-change BigWig files."""

from datetime import datetime

import pandas as pd
import requests
from tqdm import tqdm

from alphagenome_tf.constants import METADATA_PATH


def fetch_foldchange_files(accession: str) -> list[dict]:
  """Get URLs for all fold-change files for an experiment accession."""
  url = (
      'https://www.encodeproject.org/search/?type=File'
      '&status=released'
      f'&dataset=/experiments/{accession}/'
      '&output_type=fold change over control'
      '&assembly=GRCh38'
      '&field=accession'
      '&field=href'
      '&field=cloud_metadata'
      '&frame=object'
      '&format=json'
      '&limit=all'
  )
  try:
    response = requests.get(
        url, headers={'accept': 'application/json'}, timeout=30
    )
    response.raise_for_status()
    return response.json().get('@graph', [])
  except requests.HTTPError as error:
    if error.response.status_code == 404:
      return []
    raise
  except Exception:
    return []


def choose_download_url(file_dict: dict) -> str:
  """Use an AWS download URL if available, otherwise fall back to ENCODE."""
  cloud = file_dict.get('cloud_metadata') or {}
  return cloud.get('url') or f"https://www.encodeproject.org{file_dict.get('href')}"


def download_foldchange_metadata() -> None:
  """Write BigWig URL manifests for HepG2 and K562."""
  for cell_type in ['hepg2', 'k562']:
    print(f'Downloading metadata for cell type {cell_type}...')
    meta = pd.read_csv(METADATA_PATH / f'encode_{cell_type}_summary.csv')
    all_files = []
    for target, group in tqdm(
        meta.groupby('Target of assay'), desc='Number of TFs processed'
    ):
      for accession in group['Accession']:
        files = fetch_foldchange_files(accession)
        if files:
          for file_dict in files:
            all_files.append({
                'target': target,
                'study': accession,
                'file_accession': file_dict['accession'],
                'download_url': choose_download_url(file_dict),
            })

    file_df = pd.DataFrame(all_files)
    file_df.to_csv(METADATA_PATH / f'encode_{cell_type}_urls.csv')
    print(f'Finished downloading metadata for cell type {cell_type}')


if __name__ == '__main__':
  print(datetime.now())
  download_foldchange_metadata()
