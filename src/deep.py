"""Réseaux de neurones (PyTorch, processeur) pour classer les réclamations.

Contenu : vocabulaire, embeddings word2vec, TextCNN, BiLSTM avec attention,
entraînement avec arrêt précoce, prédiction, sauvegarde et chargement.
Les textes attendus sont ceux de la colonne « clean ».
"""

import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from data import PAD, UNK, build_vocab

SEED = 42
MAX_LEN = 256
# La moitié des processeurs logiques : au-delà, les calculs ralentissent (mesuré sur notre PC)
torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


# --- Vocabulaire ---

class Vocab:
    """Transforme un texte en liste de numéros (0 = <pad>, 1 = <unk>)."""

    def __init__(self, stoi: dict):
        self.stoi = stoi
        self.itos = list(stoi)
        assert stoi[PAD] == 0 and stoi[UNK] == 1

    @classmethod
    def from_texts(cls, texts, min_count=3, max_size=40_000):
        return cls(build_vocab(texts, min_count, max_size))

    def __len__(self):
        return len(self.stoi)

    def encode(self, text: str, max_len: int | None = MAX_LEN) -> list:
        # Un texte vide devient un seul <unk>, pour que les modèles aient une entrée
        return [self.stoi.get(w, 1) for w in text.split()[:max_len]] or [1]


# --- Lots de textes ---

def make_batches(lengths, batch_size, rng=None):
    """Regroupe des textes de longueurs proches, pour limiter le remplissage.

    Avec rng, les textes sont mélangés, puis triés seulement à l'intérieur de
    groupes de 50 lots : l'ordre reste aléatoire d'une époque à l'autre.
    """
    lengths = np.asarray(lengths)
    if rng is None:
        order = np.argsort(lengths, kind="stable")
        return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    order, pool = rng.permutation(len(lengths)), batch_size * 50
    batches = []
    for i in range(0, len(order), pool):
        part = order[i:i + pool]
        part = part[np.argsort(lengths[part], kind="stable")]
        batches += [part[j:j + batch_size] for j in range(0, len(part), batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]


def collate(sequences):
    """Complète les textes d'un lot avec <pad> jusqu'au plus long."""
    lengths = torch.tensor([len(s) for s in sequences])
    ids = torch.zeros(len(sequences), int(lengths.max()), dtype=torch.long)
    for i, s in enumerate(sequences):
        ids[i, :len(s)] = torch.tensor(s)
    return ids, lengths


# --- Modèles ---

def make_embedding(vocab_size, dim, vectors=None):
    emb = nn.Embedding(vocab_size, dim, padding_idx=0)
    with torch.no_grad():
        if vectors is None:
            emb.weight.uniform_(-0.25, 0.25)
        else:
            emb.weight.copy_(torch.as_tensor(vectors))
        emb.weight[0] = 0
    return emb


class TextCNN(nn.Module):
    """Détecte des expressions de 3, 4 ou 5 mots, où qu'elles soient dans le texte."""

    def __init__(self, vocab_size, n_classes, emb_dim=100, n_filters=128, widths=(3, 4, 5), dropout=0.5, vectors=None):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, n_classes=n_classes, emb_dim=emb_dim, n_filters=n_filters,
                           widths=list(widths), dropout=dropout)
        self.widths = widths
        self.embedding = make_embedding(vocab_size, emb_dim, vectors)
        self.convs = nn.ModuleList(nn.Conv1d(emb_dim, n_filters, w) for w in widths)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(n_filters * len(widths), n_classes)

    def forward(self, ids, lengths):
        if ids.shape[1] < max(self.widths):  # texte plus court que le plus grand filtre
            ids = nn.functional.pad(ids, (0, max(self.widths) - ids.shape[1]))
        x = self.embedding(ids).transpose(1, 2)
        pooled = []
        for width, conv in zip(self.widths, self.convs):
            h = torch.relu(conv(x))
            # Les fenêtres qui débordent sur le remplissage sont ignorées : la
            # réponse ne dépend donc pas des autres textes du lot
            last = (lengths - width).clamp(min=0).unsqueeze(1)
            outside = torch.arange(h.shape[2]).unsqueeze(0) > last
            pooled.append(h.masked_fill(outside.unsqueeze(1), 0).amax(dim=2))
        return self.output(self.dropout(torch.cat(pooled, dim=1)))


def reverse_words(x, lengths):
    """Inverse l'ordre des mots de chaque texte en laissant le remplissage à la fin."""
    t, n = torch.arange(x.shape[1]).unsqueeze(0), lengths.unsqueeze(1)
    index = torch.where(t < n, n - 1 - t, t)
    return x.gather(1, index.unsqueeze(2).expand_as(x))


class BiLSTMAttention(nn.Module):
    """Lit le texte dans les deux sens, puis donne un poids d'attention à chaque mot."""

    def __init__(self, vocab_size, n_classes, emb_dim=100, hidden=128, dropout=0.4, vectors=None):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, n_classes=n_classes, emb_dim=emb_dim, hidden=hidden, dropout=dropout)
        self.embedding = make_embedding(vocab_size, emb_dim, vectors)
        # Un LSTM par sens de lecture. C'est équivalent à bidirectional=True avec des
        # séquences « packed », mais environ 4 fois plus rapide sur processeur.
        self.forward_lstm = nn.LSTM(emb_dim, hidden, batch_first=True)
        self.backward_lstm = nn.LSTM(emb_dim, hidden, batch_first=True)
        # Attention additive : score = v · tanh(W h)
        self.attention = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1, bias=False))
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(2 * hidden, n_classes)

    def forward(self, ids, lengths, return_attention=False):
        x = self.dropout(self.embedding(ids))
        left_to_right = self.forward_lstm(x)[0]
        right_to_left = reverse_words(self.backward_lstm(reverse_words(x, lengths))[0], lengths)
        h = torch.cat([left_to_right, right_to_left], dim=2)
        scores = self.attention(h).squeeze(2).masked_fill(ids == 0, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        logits = self.output(self.dropout((weights.unsqueeze(2) * h).sum(dim=1)))
        return (logits, weights) if return_attention else logits


MODELS = {"TextCNN": TextCNN, "BiLSTMAttention": BiLSTMAttention}


# --- Entraînement et prédiction ---

@torch.no_grad()
def predict_proba(model, sequences, batch_size=256):
    """Probabilités (n_textes, n_classes), dans l'ordre des textes donnés."""
    model.eval()
    probs = np.zeros((len(sequences), model.config["n_classes"]), dtype=np.float32)
    for batch in make_batches([len(s) for s in sequences], batch_size):
        ids, lengths = collate([sequences[i] for i in batch])
        probs[batch] = torch.softmax(model(ids, lengths), dim=1).numpy()
    return probs


def train_model(model, x_train, y_train, x_valid, y_valid, max_epochs=10, patience=2, batch_size=64,
                lr=2e-3, weight_decay=1e-4, clip=1.0, seed=SEED, name="modèle", log_file=None):
    """Entraîne le modèle et garde les poids de la meilleure époque.

    Le score suivi est le F1 macro de validation ; on s'arrête après
    « patience » époques sans progrès. Renvoie l'historique par époque.
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)
    y = torch.tensor(np.asarray(y_train), dtype=torch.long)
    counts = torch.bincount(y, minlength=model.config["n_classes"]).float()
    # Les erreurs sur les petites équipes coûtent plus cher (équivalent de « balanced »)
    loss_fn = nn.CrossEntropyLoss(weight=len(y) / (len(counts) * counts))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    lengths = [len(s) for s in x_train]

    history, best_f1, best_state = [], -1.0, None
    for epoch in range(1, max_epochs + 1):
        start, total = time.perf_counter(), 0.0
        model.train()
        for batch in make_batches(lengths, batch_size, rng):
            ids, batch_lengths = collate([x_train[i] for i in batch])
            loss = loss_fn(model(ids, batch_lengths), y[batch])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            total += loss.item() * len(batch)
        f1 = f1_score(y_valid, predict_proba(model, x_valid).argmax(axis=1), average="macro")
        history.append({"époque": epoch, "perte": total / len(y), "F1 validation": f1,
                        "durée (s)": time.perf_counter() - start})
        line = f"{name} · époque {epoch} · perte {total / len(y):.3f} · F1 validation {f1:.4f} · {history[-1]['durée (s)']:.0f} s"
        print(line, flush=True)
        if log_file:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        if f1 > best_f1:
            best_f1, best_epoch, best_state = f1, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    if log_file:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"{name} · terminé, meilleure époque {best_epoch}\n")
    return history


# --- Embeddings pré-entraînés : word2vec (skip-gram, negative sampling) ---

def train_word2vec(sequences, vocab_size, dim=100, window=5, negatives=5, epochs=5, batch_size=16_384,
                   lr=0.003, subsample=1e-4, max_seconds=600, seed=SEED):
    """Apprend un vecteur par mot en prédisant ses voisins.

    Pour chaque couple (mot, voisin) réel, le modèle doit donner un score élevé,
    et un score faible à des voisins tirés au hasard (« negative sampling »).
    Renvoie les vecteurs et la perte moyenne de chaque époque.
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)
    words = np.concatenate([np.asarray(s) for s in sequences])
    docs = np.repeat(np.arange(len(sequences)), [len(s) for s in sequences])
    keep = words > 1  # ni <pad> ni <unk>
    words, docs = words[keep], docs[keep]
    freq = np.bincount(words, minlength=vocab_size) / len(words)
    # Les mots très fréquents (« the ») sont souvent sautés : ils apprennent peu
    keep_prob = np.minimum(1, np.sqrt(subsample / np.maximum(freq, 1e-12)))
    # Tirage des faux voisins par table : fréquence puissance 0,75
    noise = freq ** 0.75
    table = torch.from_numpy(rng.choice(vocab_size, size=5_000_000, p=noise / noise.sum()))

    center = nn.Embedding(vocab_size, dim, sparse=True)
    context = nn.Embedding(vocab_size, dim, sparse=True)
    nn.init.uniform_(center.weight, -0.5 / dim, 0.5 / dim)
    nn.init.zeros_(context.weight)
    optimizer = torch.optim.SparseAdam([center.weight, context.weight], lr=lr)

    start, losses = time.perf_counter(), []
    for _ in range(epochs):
        kept = rng.random(len(words)) < keep_prob[words]
        w, d = words[kept], docs[kept]
        reach = rng.integers(1, window + 1, size=len(w))  # fenêtre de taille variable
        pairs = []
        for gap in range(1, window + 1):
            same = d[:-gap] == d[gap:]
            left, right = same & (reach[:-gap] >= gap), same & (reach[gap:] >= gap)
            pairs.append(np.stack([w[:-gap][left], w[gap:][left]]))
            pairs.append(np.stack([w[gap:][right], w[:-gap][right]]))
        pairs = torch.from_numpy(np.concatenate(pairs, axis=1)[:, rng.permutation(sum(p.shape[1] for p in pairs))])
        total, seen = 0.0, 0
        for i in range(0, pairs.shape[1], batch_size):
            c, o = pairs[:, i:i + batch_size]
            neg = table[torch.randint(len(table), (len(c), negatives))]
            v = center(c)
            positive = (v * context(o)).sum(1)
            negative = torch.bmm(context(neg), v.unsqueeze(2)).squeeze(2)
            loss = -(nn.functional.logsigmoid(positive).mean() + nn.functional.logsigmoid(-negative).sum(1).mean())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total, seen = total + loss.item() * len(c), seen + len(c)
            if time.perf_counter() - start > max_seconds:
                break
        losses.append(total / seen)
        if time.perf_counter() - start > max_seconds:
            break
    return center.weight.detach().numpy().copy(), losses


def scale_vectors(vectors, std=0.25 / 3 ** 0.5):
    """Met les vecteurs à la même échelle que l'initialisation aléatoire.

    Sans cela, on comparerait aussi deux échelles et pas seulement deux contenus.
    """
    return (vectors - vectors[2:].mean(axis=0)) / vectors[2:].std() * std


def nearest_words(vectors, vocab, word, k=6):
    unit = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)
    scores = unit @ unit[vocab.stoi[word]]
    scores[[0, 1, vocab.stoi[word]]] = -1
    return [vocab.itos[i] for i in scores.argsort()[::-1][:k]]


# --- Sauvegarde ---

def save_model(folder, model, vocab, labels, max_len=MAX_LEN):
    """Écrit model.pt (poids), vocab.json (mots) et config.json (architecture, équipes)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "model.pt")
    (folder / "vocab.json").write_text(json.dumps(vocab.stoi, ensure_ascii=False), encoding="utf-8")
    config = {"model": type(model).__name__, "params": model.config, "labels": list(labels), "max_len": max_len}
    (folder / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")


def load_model(folder):
    """Renvoie (modèle, vocabulaire, configuration)."""
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    vocab = Vocab(json.loads((folder / "vocab.json").read_text(encoding="utf-8")))
    model = MODELS[config["model"]](**config["params"])
    model.load_state_dict(torch.load(folder / "model.pt", weights_only=True))
    model.eval()
    return model, vocab, config
