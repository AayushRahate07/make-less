# ============================================================
# MAKELESS
# Character-Level Bigram Language Model
# Statistical + Neural Implementations
#
# Run from the MakeLess project root:
#     python src/makeless.txt
#
# Dataset expected at:
#     data/places.txt
# One locality name per line.
# ============================================================

from pathlib import Path
import re
import torch
import torch.nn.functional as F


# ============================================================
# 1. CONFIGURATION
# ============================================================

# Locate the project directory from this file's location.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "places.txt"

# Fixed seed makes the split, initial weights and generations repeatable.
torch.manual_seed(42)

# Training settings.
TRAIN_FRACTION = 0.80
EPOCHS = 100
LEARNING_RATE = 0.05
SMOOTHING_ALPHA = 1.0
NUM_GENERATIONS = 20
MAX_NAME_LENGTH = 30


# ============================================================
# 2. LOAD AND PREPROCESS DATA
# ============================================================

# Read one locality name from each line of places.txt.
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Create data/places.txt and put one locality name per line."
    )

with open(DATA_PATH, "r", encoding="utf-8") as file:
    raw_words = file.read().splitlines()

# Lowercase names and remove spaces, punctuation and non-English letters.
# Example: "Viman Nagar" becomes "vimannagar".
words = [re.sub(r"[^a-z]", "", word.lower()) for word in raw_words]

# Remove blank lines.
words = [word for word in words if word]

# Remove duplicates without changing the original order.
words = list(dict.fromkeys(words))

if len(words) < 2:
    raise ValueError("Dataset must contain at least two unique locality names.")

print("=" * 60)
print("MAKELESS - DATASET INSPECTION")
print("=" * 60)
print("Unique names:", len(words))
print("First 10 names:", words[:10])
print("Last 10 names:", words[-10:])
print("Shortest name:", min(words, key=len))
print("Longest name:", max(words, key=len))
print("Average name length:", round(sum(map(len, words)) / len(words), 2))


# ============================================================
# 3. BUILD VOCABULARY
# ============================================================

# Collect all unique characters and sort them for stable character IDs.
chars = sorted(set("".join(words)))

# '.' is a special token used to mark both the start and end of a name.
stoi = {".": 0}

# Assign each ordinary character a unique integer ID.
for index, character in enumerate(chars, start=1):
    stoi[character] = index

# Reverse mapping: integer ID back to character.
itos = {index: character for character, index in stoi.items()}

vocab_size = len(stoi)

print("\n" + "=" * 60)
print("VOCABULARY")
print("=" * 60)
print("Characters:", chars)
print("Vocabulary size (including '.'): ", vocab_size)
print("Character-to-ID mapping:", stoi)


# ============================================================
# 4. ENCODING / DECODING SANITY CHECK
# ============================================================

sample = words[0]

# Encode each character as its integer ID.
encoded = [stoi[character] for character in sample]

# Decode the IDs back into the original characters.
decoded = "".join(itos[index] for index in encoded)

print("\nEncoding test:")
print("Original:", sample)
print("Encoded:", encoded)
print("Decoded:", decoded)

# Stop immediately if encoding and decoding do not round-trip correctly.
assert decoded == sample, "Encoding/decoding failed!"
print("Encoding test passed!")


# ============================================================
# 5. TRAIN / VALIDATION SPLIT
# ============================================================

# Shuffle locality names reproducibly, then split by whole names.
# Splitting by names avoids putting characters from the same name
# into both training and validation sets.
permutation = torch.randperm(len(words)).tolist()
shuffled_words = [words[index] for index in permutation]

split_index = max(1, int(TRAIN_FRACTION * len(shuffled_words)))
split_index = min(split_index, len(shuffled_words) - 1)

train_words = shuffled_words[:split_index]
val_words = shuffled_words[split_index:]

print("\nDataset split:")
print("Training names:", len(train_words))
print("Validation names:", len(val_words))


# ============================================================
# 6. BUILD BIGRAM TRAINING PAIRS
# ============================================================

def build_bigram_pairs(name_list):
    """Turn names into (current-character, next-character) ID pairs."""
    inputs = []
    targets = []

    for word in name_list:
        # Add start/end markers.
        # Example: "pune" -> ['.', 'p', 'u', 'n', 'e', '.']
        context = [stoi["."]] + [stoi[character] for character in word]
        context.append(stoi["."])

        # Each character is an input; the following character is its target.
        for current_character, next_character in zip(context, context[1:]):
            inputs.append(current_character)
            targets.append(next_character)

    # Long tensors are required for indexing and cross-entropy targets.
    return (
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
    )


train_x, train_y = build_bigram_pairs(train_words)
val_x, val_y = build_bigram_pairs(val_words)

print("\nBigram examples:")
print("Training pairs:", len(train_x))
print("Validation pairs:", len(val_x))
print("First five training pairs:")
for index in range(min(5, len(train_x))):
    print(f"  {itos[train_x[index].item()]} -> {itos[train_y[index].item()]}")


# ============================================================
# 7. STATISTICAL MODEL: COUNT MATRIX
# ============================================================

# N[current_id, next_id] counts observed character transitions.
# Rows = current character; columns = next character.
N = torch.zeros((vocab_size, vocab_size), dtype=torch.int64)

# Count transitions using training data only.
N.index_put_(
    (train_x, train_y),
    torch.ones_like(train_x),
    accumulate=True,
)

print("\n" + "=" * 60)
print("STATISTICAL BIGRAM MODEL")
print("=" * 60)
print("Count matrix shape:", tuple(N.shape))
print("Total training transitions:", N.sum().item())


# ============================================================
# 8. STATISTICAL MODEL: PROBABILITY MATRIX
# ============================================================

# Add-one (Laplace) smoothing gives every possible transition
# a small non-zero count, including transitions absent in training.
P = N.float() + SMOOTHING_ALPHA

# Normalise each row so it sums to 1.
# Each row is P(next_character | current_character).
P = P / P.sum(dim=1, keepdim=True)

print("Probability matrix shape:", tuple(P.shape))
print("First five row sums:", P.sum(dim=1)[:5])


# ============================================================
# 9. STATISTICAL MODEL: EVALUATION
# ============================================================

def evaluate_statistical_model(inputs, targets):
    # Select the probability assigned to each actual next character.
    selected_probabilities = P[inputs, targets]

    # Mean negative log-likelihood: lower values indicate better predictions.
    return -torch.log(selected_probabilities).mean().item()


stat_train_nll = evaluate_statistical_model(train_x, train_y)
stat_val_nll = evaluate_statistical_model(val_x, val_y)

print("\nStatistical model NLL:")
print(f"Training NLL:   {stat_train_nll:.4f}")
print(f"Validation NLL: {stat_val_nll:.4f}")


# ============================================================
# 10. STATISTICAL MODEL: GENERATION
# ============================================================

def generate_statistical_name():
    # Begin from the special start token.
    current_id = stoi["."]
    generated_characters = []

    for _ in range(MAX_NAME_LENGTH):
        # Sample one next-character ID from the current row distribution.
        next_id = torch.multinomial(P[current_id], num_samples=1).item()

        # The special token marks the end of the generated name.
        if next_id == stoi["."]:
            break

        generated_characters.append(itos[next_id])
        current_id = next_id

    return "".join(generated_characters)


print("\nStatistical model generations:")
for _ in range(NUM_GENERATIONS):
    print(" ", generate_statistical_name())


# ============================================================
# 11. NEURAL BIGRAM MODEL: ONE-HOT INPUTS
# ============================================================

# One-hot encoding represents each input character as a vector
# containing one 1 and zeros everywhere else.
#
# Example with vocabulary size 5:
# character ID 2 -> [0, 0, 1, 0, 0]
train_x_onehot = F.one_hot(train_x, num_classes=vocab_size).float()
val_x_onehot = F.one_hot(val_x, num_classes=vocab_size).float()

print("\n" + "=" * 60)
print("NEURAL BIGRAM MODEL")
print("=" * 60)
print("Training one-hot shape:", tuple(train_x_onehot.shape))
print("Validation one-hot shape:", tuple(val_x_onehot.shape))


# ============================================================
# 12. NEURAL MODEL: LEARNABLE WEIGHTS
# ============================================================

# Each row represents an input character.
# Each column represents a possible next character.
# Values start randomly and are adjusted during training.
W = torch.randn((vocab_size, vocab_size), requires_grad=True)

print("Weight matrix shape:", tuple(W.shape))
print("Trainable parameters:", W.numel())


# ============================================================
# 13. NEURAL MODEL: INITIAL FORWARD PASS
# ============================================================

# Matrix multiplication selects the weight row for each one-hot input.
# Resulting values are raw scores called logits.
initial_logits = train_x_onehot @ W

# Cross-entropy expects raw logits and the correct target IDs.
initial_loss = F.cross_entropy(initial_logits, train_y)

print("Initial neural cross-entropy loss:", round(initial_loss.item(), 4))


# ============================================================
# 14. NEURAL MODEL: TRAINING
# ============================================================

# Adam adapts the update size for each weight.
# It is a convenient optimiser for this small neural model.
optimizer = torch.optim.Adam([W], lr=LEARNING_RATE)

print("\nTraining neural bigram model...")

for epoch in range(EPOCHS):
    # FORWARD PASS:
    # Calculate scores for every possible next character.
    logits = train_x_onehot @ W

    # LOSS:
    # Compare predicted scores with the correct next-character IDs.
    loss = F.cross_entropy(logits, train_y)

    # Clear gradients left over from the previous training iteration.
    optimizer.zero_grad()

    # BACKPROPAGATION:
    # Calculate the gradient of the loss with respect to every weight.
    loss.backward()

    # OPTIMISER STEP:
    # Update W to reduce the loss.
    optimizer.step()

    # Evaluate validation loss without calculating gradients.
if (epoch + 1) % 10 == 0:
    with torch.no_grad():
        val_logits = val_x_onehot @ W
        val_loss = F.cross_entropy(val_logits, val_y)

    print(
        f"Epoch {epoch + 1:4d} | "
        f"Train: {loss.item():.4f} | "
        f"Validation: {val_loss.item():.4f}"
    )

    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch + 1:4d}/{EPOCHS}, training loss: {loss.item():.4f}")


# ============================================================
# 15. NEURAL MODEL: EVALUATION
# ============================================================

# Evaluation does not need gradient tracking.
with torch.no_grad():
    train_logits = train_x_onehot @ W
    val_logits = val_x_onehot @ W

    neural_train_nll = F.cross_entropy(train_logits, train_y).item()
    neural_val_nll = F.cross_entropy(val_logits, val_y).item()

print("\nNeural model NLL:")
print(f"Training NLL:   {neural_train_nll:.4f}")
print(f"Validation NLL: {neural_val_nll:.4f}")


# ============================================================
# 16. NEURAL MODEL: GENERATION
# ============================================================

def generate_neural_name():
    # Start from the special beginning token.
    current_id = stoi["."]
    generated_characters = []

    for _ in range(MAX_NAME_LENGTH):
        # Build a one-hot vector for the current character.
        current_onehot = F.one_hot(
            torch.tensor([current_id]),
            num_classes=vocab_size,
        ).float()

        # Get raw scores and convert them into probabilities.
        with torch.no_grad():
            logits = current_onehot @ W
            probabilities = F.softmax(logits, dim=1)

        # Sample the next character from the predicted distribution.
        next_id = torch.multinomial(probabilities[0], num_samples=1).item()

        # Stop when the end token is sampled.
        if next_id == stoi["."]:
            break

        generated_characters.append(itos[next_id])
        current_id = next_id

    return "".join(generated_characters)


print("\nNeural model generations:")
for _ in range(NUM_GENERATIONS):
    print(" ", generate_neural_name())


# ============================================================
# 17. FINAL COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("MAKELESS - MODEL COMPARISON")
print("=" * 60)
print(f"{'Model':<22}{'Train NLL':>14}{'Validation NLL':>20}")
print("-" * 56)
print(f"{'Statistical Bigram':<22}{stat_train_nll:>14.4f}{stat_val_nll:>20.4f}")
print(f"{'Neural Bigram':<22}{neural_train_nll:>14.4f}{neural_val_nll:>20.4f}")

print("\nDone. Both models used the same vocabulary and train/validation split.")
