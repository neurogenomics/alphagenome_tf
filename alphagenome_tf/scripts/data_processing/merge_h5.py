'''
h5_merge.py

Merge h5 files using the mean where multiple experiments map to the same target.
Adapted from Borzoi codebase.
'''
import argparse
import os
import sys

import h5py
import numpy as np

def main():
    parser = argparse.ArgumentParser(
        description='Merge h5 files'
    )
    parser.add_argument('out_h5_file', type=str,
        help='Output merged HDF5 file')
    parser.add_argument('in_h5_files', type=str, nargs='+',
        help='Input HDF5 files to merge (2 or more)')
    parser.add_argument('-v', '--verbose', 
        default=False, action='store_true',
        help='Verbose output')
    parser.add_argument('-w', '--overwrite', 
        default=False, action='store_true',
        help='Overwrite existing output file')
    parser.add_argument('-z', '--gzip', 
        default=False, action='store_true',
        help='Use gzip compression')
    args = parser.parse_args()

    in_h5_files = args.in_h5_files
    out_file = args.out_h5_file

    # Check output file
    if os.path.isfile(out_file) and not args.overwrite:
        parser.error('%s exists. Please remove.' % out_file)

    # Validate input
    if len(in_h5_files) < 2:
        parser.error('Must provide at least two input h5 files to merge.')
    
    # Verify all input files exist
    for in_file in in_h5_files:
        if not os.path.exists(in_file):
            parser.error(f'Input file not found: {in_file}')
    
    if args.verbose:
        print(f"Merging {len(in_h5_files)} files into {out_file}")

    compression_args = {}
    if args.gzip:
        compression_args['compression'] = 'gzip'
        compression_args['shuffle'] = True

    # open input h5
    in_h5_opens = [h5py.File(file) for file in in_h5_files]
    in_num = len(in_h5_opens)

    # take keys union
    in_keys = set()
    for in_h5_open in in_h5_opens:
        in_keys |= in_h5_open.keys()

    # open output file
    out_h5_open = h5py.File(out_file, 'w')

    for out_key in in_keys:
        if args.verbose:
            print(out_key)

        # initialize array
        for i in range(in_num):
            if out_key in in_h5_opens[i]:
                in_key_len = len(in_h5_opens[i][out_key])
                break
        in_key_data = np.zeros((in_num,in_key_len), dtype='float32')

        # read data
        for i in range(in_num):
            if out_key in in_h5_opens[i]:
                in_key_data[i] = np.array(in_h5_opens[i][out_key])
            else:
                print('%s missing %s' % (in_h5_files[i], out_key), file=sys.stderr)

        # summarize
        out_key_data = in_key_data.mean(axis=0)

        # convert to float16 ensuring values are in range
        out_key_data = np.clip(out_key_data, np.finfo(np.float16).min, np.finfo(np.float16).max)
        out_key_data = out_key_data.astype('float16')

        # write
        out_h5_open.create_dataset(out_key, data=out_key_data,
                                   dtype='float16', **compression_args)

    out_h5_open.close()

if __name__ == '__main__':
    main()