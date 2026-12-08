"""Symmetric Keras Autoencoder architecture and `tf.data.Dataset` input pipelines."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers


def build_autoencoder(
    input_dim: int,
    hidden_dims: Sequence[int] = (64, 32),
    latent_dim: int = 6,
    dropout_rate: float = 0.1,
    l2_reg: float = 1e-5,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Build a symmetric undercomplete Autoencoder with BatchNorm and Dropout.

    Design rationale:
    - Undercomplete bottleneck (`latent_dim < input_dim`) forces the network to learn
      a compressed manifold of legitimate mobile money transactions rather than the
      trivial identity function.
    - `BatchNormalization` before activation stabilizes gradients across heavy-tailed
      financial features and accelerates convergence.
    - `Dropout` + mild L2 regularization discourage memorization of noisy legit rows.
    - Linear output activation matches unbounded `RobustScaler`-transformed targets.
    """
    if input_dim <= 0:
        raise ValueError(f"input_dim must be positive, got {input_dim}.")
    if latent_dim <= 0 or latent_dim >= input_dim:
        raise ValueError(
            f"latent_dim ({latent_dim}) must be strictly between 0 and input_dim ({input_dim}) "
            "to enforce an undercomplete bottleneck."
        )

    reg = regularizers.L2(l2_reg) if l2_reg > 0 else None

    inputs = keras.Input(shape=(input_dim,), name="transaction_features")
    x = inputs

    # Symmetric Encoder
    for idx, units in enumerate(hidden_dims, start=1):
        x = layers.Dense(
            units,
            use_bias=False,
            kernel_initializer="he_normal",
            kernel_regularizer=reg,
            name=f"enc_dense_{idx}",
        )(x)
        x = layers.BatchNormalization(name=f"enc_bn_{idx}")(x)
        x = layers.Activation("relu", name=f"enc_relu_{idx}")(x)
        if dropout_rate > 0:
            x = layers.Dropout(dropout_rate, name=f"enc_dropout_{idx}")(x)

    # Latent Bottleneck
    latent = layers.Dense(
        latent_dim,
        activation="relu",
        kernel_initializer="he_normal",
        kernel_regularizer=reg,
        name="bottleneck",
    )(x)

    # Symmetric Decoder (mirror of encoder hidden dimensions)
    x = latent
    for idx, units in enumerate(reversed(hidden_dims), start=1):
        x = layers.Dense(
            units,
            use_bias=False,
            kernel_initializer="he_normal",
            kernel_regularizer=reg,
            name=f"dec_dense_{idx}",
        )(x)
        x = layers.BatchNormalization(name=f"dec_bn_{idx}")(x)
        x = layers.Activation("relu", name=f"dec_relu_{idx}")(x)
        if dropout_rate > 0:
            x = layers.Dropout(dropout_rate, name=f"dec_dropout_{idx}")(x)

    outputs = layers.Dense(input_dim, activation="linear", name="reconstruction")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="paysim_fraud_autoencoder")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0),
        loss="mse",
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model


def make_autoencoder_dataset(
    X: np.ndarray,
    batch_size: int = 1024,
    shuffle: bool = True,
    seed: int = 42,
) -> tf.data.Dataset:
    """Create a prefetched `tf.data.Dataset` yielding `(x, x)` self-supervised pairs."""
    X_f32 = np.asarray(X, dtype=np.float32)
    ds = tf.data.Dataset.from_tensor_slices((X_f32, X_f32))
    ds = ds.cache()
    if shuffle:
        buffer_size = min(len(X_f32), 50_000)
        ds = ds.shuffle(buffer_size=buffer_size, seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def make_inference_dataset(X: np.ndarray, batch_size: int = 4096) -> tf.data.Dataset:
    """Create a non-shuffled, prefetched `tf.data.Dataset` for batched inference."""
    X_f32 = np.asarray(X, dtype=np.float32)
    return (
        tf.data.Dataset.from_tensor_slices(X_f32)
        .batch(batch_size, drop_remainder=False)
        .prefetch(tf.data.AUTOTUNE)
    )


def compute_reconstruction_errors(
    model: keras.Model,
    X: np.ndarray,
    batch_size: int = 4096,
) -> np.ndarray:
    """Compute per-sample MSE reconstruction error (anomaly score).

    Higher error indicates the transaction deviates from the learned manifold
    of legitimate mobile money activity.
    """
    X_f32 = np.asarray(X, dtype=np.float32)
    if len(X_f32) <= batch_size:
        reconstructed = model(X_f32, training=False).numpy()
    else:
        ds = make_inference_dataset(X_f32, batch_size=batch_size)
        reconstructed = model.predict(ds, verbose=0)
    return np.mean(np.square(X_f32 - reconstructed), axis=1).astype(np.float64)
