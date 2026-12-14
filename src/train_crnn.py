import tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path
import json
import time

PROJECT_ROOT = Path('D:/VSCode/Jaringan Syaraf Tiruan')
TFDATA_DIR = PROJECT_ROOT / 'data' / 'processed' / 'tfdata'
TRAIN_TF = TFDATA_DIR / 'train.tfrecord'
VAL_TF = TFDATA_DIR / 'val.tfrecord'
MODEL_DIR = PROJECT_ROOT / 'models' / 'crnn_notebook'
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load charset mapping
charset_path = TFDATA_DIR / 'charset.json'
with open(charset_path, 'r', encoding='utf-8') as f:
    charset = json.load(f)
CHARS = charset['chars']
NUM_CLASSES = len(CHARS) + 1  # +1 for CTC blank

IMAGE_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 2

def parse_tfrecord(example_proto):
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
    # labels were encoded 1..N in charset.json; convert to 0-based by subtracting 1
    label = tf.cast(label, tf.int32) - 1
    # expand label length to shape (1,) per example so batching yields (batch,1)
    label_len = tf.expand_dims(tf.cast(parsed['label_length'], tf.int32), axis=-1)
    return img, label, label_len

def make_dataset(tfrecord_path, batch_size=BATCH_SIZE, shuffle=False):
    ds = tf.data.TFRecordDataset(str(tfrecord_path))
    ds = ds.map(parse_tfrecord, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(1024)
    # images are fixed size; labels variable -> use padded_batch
    ds = ds.padded_batch(
        batch_size,
        padded_shapes=([None, None, 3], [None], [1]),
        padding_values=(tf.constant(0.0, dtype=tf.float32), tf.constant(0, dtype=tf.int32), tf.constant(0, dtype=tf.int32)),
    )
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds

def build_crnn(input_shape=(64,64,3), num_classes=NUM_CLASSES):
    inp = layers.Input(shape=input_shape, name='image')
    x = layers.Rescaling(1./255)(inp)
    # conv blocks, avoid pooling on width
    for f in [64, 128, 256]:
        x = layers.Conv2D(f, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPool2D(pool_size=(2,1))(x)
    # collapse height dimension by averaging -> sequence along width
    x = layers.Lambda(lambda t: tf.reduce_mean(t, axis=1), name='collapse_height')(x)
    # now x shape: (batch, width, channels)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    out = layers.Dense(num_classes, activation='softmax', name='softmax')(x)
    model = models.Model(inputs=inp, outputs=out)
    return model

def ctc_loss(y_true, y_pred, input_length, label_length):
    # y_pred is probabilities (batch, time, num_classes)
    # tf.keras.backend.ctc_batch_cost expects y_true as int32 tensor
    return tf.reduce_mean(tf.keras.backend.ctc_batch_cost(y_true, y_pred, input_length, label_length))

def train():
    train_ds = make_dataset(TRAIN_TF, shuffle=True)
    val_ds = make_dataset(VAL_TF, shuffle=False)
    model = build_crnn(input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
    model.summary()
    optimizer = tf.keras.optimizers.Adam(1e-4)

    # custom training loop
    for epoch in range(1, EPOCHS+1):
        print(f'--- Epoch {epoch}/{EPOCHS} ---')
        # train
        t0 = time.time()
        train_loss = 0.0
        batches = 0
        for imgs, labels, label_lens in train_ds:
            # imgs: (b, h, w, 3), labels: (b, max_len)
            with tf.GradientTape() as tape:
                y_pred = model(imgs, training=True)  # (b, time, num_classes)
                input_lens = tf.fill([tf.shape(y_pred)[0], 1], tf.shape(y_pred)[1])
                loss = tf.keras.backend.ctc_batch_cost(labels, y_pred, input_lens, label_lens)
                loss = tf.reduce_mean(loss)
            grads = tape.gradient(loss, model.trainable_weights)
            optimizer.apply_gradients(zip(grads, model.trainable_weights))
            train_loss += float(loss)
            batches += 1
            if batches % 50 == 0:
                print(f'  batch {batches} loss {train_loss/batches:.4f}')
        t1 = time.time()
        print(f'Epoch {epoch} train loss: {train_loss/batches:.4f} time: {t1-t0:.1f}s')

        # validation
        val_loss = 0.0
        vb = 0
        for imgs, labels, label_lens in val_ds:
            y_pred = model(imgs, training=False)
            input_lens = tf.fill([tf.shape(y_pred)[0], 1], tf.shape(y_pred)[1])
            loss = tf.keras.backend.ctc_batch_cost(labels, y_pred, input_lens, label_lens)
            loss = tf.reduce_mean(loss)
            val_loss += float(loss)
            vb += 1
        if vb:
            print(f'Epoch {epoch} val loss: {val_loss/vb:.4f}')

        # save weights
        model.save(MODEL_DIR / f'crnn_epoch{epoch}.keras')
        print('Saved model to', MODEL_DIR / f'crnn_epoch{epoch}.keras')

if __name__ == '__main__':
    train()
