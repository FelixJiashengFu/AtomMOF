"""LMDB helpers for this repo's own preprocessed datasets.

Values are stored with ``pickle`` (they include pymatgen objects), so an LMDB
file can execute arbitrary code when read. Only open LMDB datasets you
generated yourself or obtained from a trusted source -- the same trust
boundary as a Python ``.pkl`` file. Prediction ``.pt`` files, by contrast,
are loaded with ``weights_only=True`` (see ``src/evaluation/_io.py``).
"""

import lmdb
import pickle

def write_lmdb(lmdb_path):
    env = lmdb.open(
        str(lmdb_path), 
        subdir=False,
        readonly=False,
        lock=True,
        readahead=False,
        meminit=False,
        max_readers=1,
        map_size=100 * 1024 * 1024 * 1024 # 100 GB
    )
    return env


def read_lmdb(lmdb_path, max_readers=32):
    env = lmdb.open(
        str(lmdb_path), 
        subdir=False,
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=max_readers,
    )
    return env

def get_data(txn, key):
    if isinstance(key, str):
        # utf-8 is a superset of ascii here: existing ascii keys are unchanged.
        key = f"{key}".encode('utf-8')
    value = txn.get(key)
    if value is None:
        raise KeyError(f"Key {key!r} not found in LMDB database.")
    data = pickle.loads(value)
    return data

def get_all_keys(txn):
    keys = [bytes(key) for key, _ in txn.cursor()]
    return keys