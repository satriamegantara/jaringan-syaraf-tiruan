from pathlib import Path
import sys
import tensorflow as tf
from tensorflow.keras.utils import image_dataset_from_directory

PROJECT_ROOT = Path('D:/VSCode/Jaringan Syaraf Tiruan')
DIGITS_DIR = PROJECT_ROOT / 'data' / 'processed' / 'digits'
print('Python exe:', sys.executable)
print('TensorFlow:', tf.__version__)
print('DIGITS_DIR exists:', DIGITS_DIR.exists())
try:
    print('top entries:', [p.name for p in DIGITS_DIR.iterdir()][:10])
except Exception as e:
    print('cannot list DIGITS_DIR entries:', e)
imgs = list(DIGITS_DIR.rglob('*.png')) + list(DIGITS_DIR.rglob('*.jpg'))
print('image count:', len(imgs))
if not DIGITS_DIR.exists() or len(imgs) == 0:
    print('No images found under DIGITS_DIR — preprocessing must run first')
    sys.exit(0)

try:
    base_train = image_dataset_from_directory(
        str(DIGITS_DIR),
        labels='inferred',
        label_mode='int',
        batch_size=8,
        image_size=(64,64),
        validation_split=0.2,
        subset='training',
        seed=123,
    )
    base_val = image_dataset_from_directory(
        str(DIGITS_DIR),
        labels='inferred',
        label_mode='int',
        batch_size=8,
        image_size=(64,64),
        validation_split=0.2,
        subset='validation',
        seed=123,
    )
    print('base_train type:', type(base_train))
    print('class_names:', getattr(base_train, 'class_names', None))
    for imgs_batch, labels_batch in base_train.take(1):
        print('batch img shape', imgs_batch.shape, 'batch labels shape', labels_batch.shape)
    print('Dataset creation OK')
except Exception as e:
    print('Error during image_dataset_from_directory:', repr(e))
    raise
