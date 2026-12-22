
import tensorflow as tf
from tensorflow.keras import layers, Model


def build_mlp_attention(vocab_size, max_length=100, embedding_dim=64):
    inputs = layers.Input(shape=(max_length,))

    x = layers.Embedding(vocab_size, embedding_dim, mask_zero=True)(inputs)

    attention = layers.MultiHeadAttention(
        num_heads=2,
        key_dim=32
    )(x, x)

    x = layers.GlobalAveragePooling1D()(attention)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs, name="MLP_Attention")

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


def build_rnn_attention(vocab_size, max_length=100, embedding_dim=64):
    inputs = layers.Input(shape=(max_length,))

    x = layers.Embedding(vocab_size, embedding_dim, mask_zero=True)(inputs)

    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=True)
    )(x)

    attention = layers.Attention()([x, x])

    x = layers.GlobalAveragePooling1D()(attention)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs, name="RNN_Attention")

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model
