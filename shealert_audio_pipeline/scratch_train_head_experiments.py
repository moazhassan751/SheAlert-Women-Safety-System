import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score, precision_score

# 1. Load data
d_train_feats = []
d_train_labels = []
for f in [0, 1, 3, 4]:
    d = np.load(f"shealert_audio_pipeline/output/cached_embeddings/fold_{f}.npz", allow_pickle=True)
    feats = np.concatenate([d["mean_embeddings"], d["max_embeddings"]], axis=1)
    d_train_feats.append(feats)
    d_train_labels.append(d["labels"])

X_train = np.concatenate(d_train_feats, axis=0)
y_train = np.concatenate(d_train_labels, axis=0)

d_val = np.load("shealert_audio_pipeline/output/cached_embeddings/fold_2.npz", allow_pickle=True)
X_val = np.concatenate([d_val["mean_embeddings"], d_val["max_embeddings"]], axis=1)
y_val = d_val["labels"]

print("Train:", X_train.shape, "Val:", X_val.shape)

# Build a refined MLP head with residual connections or layer norm
def build_model():
    inputs = tf.keras.Input(shape=(2048,))
    x = tf.keras.layers.LayerNormalization()(inputs)
    x = tf.keras.layers.Dense(512, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    outputs = tf.keras.layers.Dense(3, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)

model = build_model()
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"]
)

# Train with early stopping
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=64,
    callbacks=callbacks,
    verbose=1
)

# Evaluate standard argmax
probs = model.predict(X_val)
preds = np.argmax(probs, axis=1)

print("\n--- Standard Argmax Evaluation on Fold 2 ---")
print(classification_report(y_val, preds, target_names=["Distress", "Aggression", "Normal"], digits=4))
print("Macro-F1:", f1_score(y_val, preds, average="macro"))

# Evaluate Threshold Tuning for Safety Response
# For emergency safety: If P(Distress) > T_distress -> Distress; else if P(Aggression) > T_aggr -> Aggression; else Normal
print("\n--- Sweep of Distress Decision Threshold ---")
for t in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    t_preds = []
    for p in probs:
        if p[0] >= t:
            t_preds.append(0)
        elif p[1] >= 0.40:
            t_preds.append(1)
        else:
            t_preds.append(2)
    t_preds = np.array(t_preds)
    
    rec_dist = recall_score(y_val, t_preds, labels=[0], average=None)[0]
    rec_norm = recall_score(y_val, t_preds, labels=[2], average=None)[0]
    fa_norm = 1.0 - rec_norm
    f1_m = f1_score(y_val, t_preds, average="macro")
    print(f"Threshold {t:.2f} | Distress Recall: {rec_dist*100:.2f}% | Normal FAR: {fa_norm*100:.2f}% | Macro-F1: {f1_m*100:.2f}%")
