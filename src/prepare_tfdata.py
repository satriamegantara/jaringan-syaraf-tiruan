import tensorflow as tf
import pandas as pd
from pathlib import Path
import random
import json

PROJECT_ROOT = Path('D:/VSCode/Jaringan Syaraf Tiruan')
ANNOTATED_DIR = PROJECT_ROOT / 'data' / 'processed' / 'digits' / 'annotated'
LABELS_CSV = PROJECT_ROOT / 'data' / 'processed' / 'digits' / 'annotated_labels.csv'
OUT_DIR = PROJECT_ROOT / 'data' / 'processed' / 'tfdata'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# charset for values: digits and decimal point
CHARS = list('0123456789.')
# reserve 0 for padding; map chars -> 1..n
CHAR_TO_ID = {c: i + 1 for i, c in enumerate(CHARS)}
ID_TO_CHAR = {i + 1: c for i, c in enumerate(CHARS)}

def encode_label(s: str):
    # s expected like '123.456'
    return [CHAR_TO_ID[c] for c in s if c in CHAR_TO_ID]

def _bytes_feature(value):
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))

def _int64_list_feature(value):
    return tf.train.Feature(int64_list=tf.train.Int64List(value=list(value)))

def make_example(image_bytes, height, width, label_ids, filename):
    feature = {
        'image_raw': _bytes_feature(image_bytes),
        'height': tf.train.Feature(int64_list=tf.train.Int64List(value=[height])),
        'width': tf.train.Feature(int64_list=tf.train.Int64List(value=[width])),
        'label': _int64_list_feature(label_ids),
        'label_length': tf.train.Feature(int64_list=tf.train.Int64List(value=[len(label_ids)])),
        'filename': _bytes_feature(str(filename).encode('utf-8')),
    }
    return tf.train.Example(features=tf.train.Features(feature=feature))

def write_tfrecord(records, out_path):
    with tf.io.TFRecordWriter(str(out_path)) as writer:
        for rec in records:
            writer.write(rec.SerializeToString())

def prepare():
    if not LABELS_CSV.exists():
        raise SystemExit(f'Labels CSV not found at {LABELS_CSV}')
    df = pd.read_csv(LABELS_CSV)
    # df.file is relative to PROJECT_ROOT per earlier script
    rows = []
    for _, r in df.iterrows():
        img_path = PROJECT_ROOT / r['file']
        if not img_path.exists():
            continue
        rows.append((img_path, str(r['value'])))

    random.shuffle(rows)
    n = len(rows)
    val_n = max(1, int(0.2 * n))
    val_rows = rows[:val_n]
    train_rows = rows[val_n:]

    print(f'Found {n} samples -> train: {len(train_rows)}, val: {len(val_rows)}')

    def build_examples(rows_list):
        examples = []
        for img_path, value in rows_list:
            # read image bytes and size
            img = tf.io.gfile.GFile(str(img_path), 'rb').read()
            try:
                decoded = tf.image.decode_image(img, channels=3)
                h = int(decoded.shape[0])
                w = int(decoded.shape[1])
            except Exception:
                # fallback: try PIL via tensorflow
                img_t = tf.io.decode_jpeg(img, channels=3)
                h = int(img_t.shape[0])
                w = int(img_t.shape[1])
            label_ids = encode_label(value)
            ex = make_example(img, h, w, label_ids, img_path.name)
            examples.append(ex)
        return examples

    train_examples = build_examples(train_rows)
    val_examples = build_examples(val_rows)

    train_path = OUT_DIR / 'train.tfrecord'
    val_path = OUT_DIR / 'val.tfrecord'
    print('Writing train TFRecord to', train_path)
    write_tfrecord(train_examples, train_path)
    print('Writing val TFRecord to', val_path)
    write_tfrecord(val_examples, val_path)

    # save charset mapping for later
    mapping_path = OUT_DIR / 'charset.json'
    json.dump({'chars': CHARS, 'char_to_id': CHAR_TO_ID, 'id_to_char': ID_TO_CHAR}, open(mapping_path, 'w', encoding='utf-8'))
    print('Wrote charset mapping to', mapping_path)

def parse_example(example_proto):
    # parse TFRecord into tensors
    feature_description = {
        'image_raw': tf.io.FixedLenFeature([], tf.string),
        'height': tf.io.FixedLenFeature([], tf.int64),
        'width': tf.io.FixedLenFeature([], tf.int64),
        'label': tf.io.VarLenFeature(tf.int64),
        'label_length': tf.io.FixedLenFeature([], tf.int64),
        'filename': tf.io.FixedLenFeature([], tf.string),
    }
    parsed = tf.io.parse_single_example(example_proto, feature_description)
    img = tf.io.decode_image(parsed['image_raw'], channels=3)
    img = tf.image.convert_image_dtype(img, tf.float32)
    label = tf.sparse.to_dense(parsed['label'])
    return img, label

if __name__ == '__main__':
    prepare()
