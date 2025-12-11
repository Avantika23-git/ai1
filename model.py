import numpy as np

# -----------------------
# LOAD TRAINING TEXT
# -----------------------
data = open("input.txt", "r").read()
chars = list(set(data))
data_size, vocab_size = len(data), len(chars)
print("Unique characters:", chars)
print("Vocabulary size:", vocab_size)

# Mapping chars to indices
char_to_ix = { ch:i for i,ch in enumerate(chars) }
ix_to_char = { i:ch for i,ch in enumerate(chars) }

# -----------------------
# HYPERPARAMETERS
# -----------------------
hidden_size = 150      # larger hidden size for better memory
seq_length  = 25
learning_rate = 1e-2   # smaller learning rate to avoid inf loss
max_iters = 5000       # fixed iterations

# -----------------------
# INITIALIZE WEIGHTS
# -----------------------
Wxh = np.random.randn(hidden_size, vocab_size) * 0.01
Whh = np.random.randn(hidden_size, hidden_size) * 0.01
Why = np.random.randn(vocab_size, hidden_size) * 0.01
bh  = np.zeros((hidden_size, 1))
by  = np.zeros((vocab_size, 1))

# -----------------------
# SAMPLE FUNCTION
# -----------------------
def sample(h, seed_ix, n):
    x = np.zeros((vocab_size, 1))
    x[seed_ix] = 1
    ixes = []

    for t in range(n):
        h = np.tanh(np.dot(Wxh, x) + np.dot(Whh, h) + bh)
        y = np.dot(Why, h) + by

        e = np.exp(y - np.max(y))  # stable softmax
        p = e / np.sum(e)

        ix = np.random.choice(range(vocab_size), p=p.ravel())
        x = np.zeros((vocab_size, 1))
        x[ix] = 1
        ixes.append(ix)

    return ''.join(ix_to_char[i] for i in ixes)

# -----------------------
# LOSS + BACKPROP
# -----------------------
def lossFun(inputs, targets, hprev):
    xs, hs, ys, ps = {}, {}, {}, {}
    hs[-1] = np.copy(hprev)
    loss = 0

    # FORWARD PASS
    for t in range(len(inputs)):
        xs[t] = np.zeros((vocab_size,1))
        xs[t][inputs[t]] = 1
        
        hs[t] = np.tanh(np.dot(Wxh, xs[t]) + np.dot(Whh, hs[t-1]) + bh)
        ys[t] = np.dot(Why, hs[t]) + by
        
        e = np.exp(ys[t] - np.max(ys[t]))
        ps[t] = e / np.sum(e)

        # avoid log(0)
        loss += -np.log(ps[t][targets[t],0] + 1e-8)

    # BACKWARD PASS
    dWxh, dWhh, dWhy = np.zeros_like(Wxh), np.zeros_like(Whh), np.zeros_like(Why)
    dbh, dby = np.zeros_like(bh), np.zeros_like(by)
    dhnext = np.zeros_like(hs[0])

    for t in reversed(range(len(inputs))):
        dy = np.copy(ps[t])
        dy[targets[t]] -= 1

        dWhy += np.dot(dy, hs[t].T)
        dby  += dy

        dh = np.dot(Why.T, dy) + dhnext
        dhraw = (1 - hs[t] * hs[t]) * dh
        
        dbh += dhraw
        dWxh += np.dot(dhraw, xs[t].T)
        dWhh += np.dot(dhraw, hs[t-1].T)
        dhnext = np.dot(Whh.T, dhraw)

    # GRADIENT CLIPPING
    for dparam in [dWxh, dWhh, dWhy, dbh, dby]:
        np.clip(dparam, -5, 5, out=dparam)

    return loss, dWxh, dWhh, dWhy, dbh, dby, hs[len(inputs)-1]

# -----------------------
# TRAINING LOOP
# -----------------------
hprev = np.zeros((hidden_size, 1))
p = 0

for n in range(max_iters):

    if p + seq_length + 1 >= len(data):
        hprev = np.zeros((hidden_size, 1))
        p = 0

    inputs  = [char_to_ix[ch] for ch in data[p:p+seq_length]]
    targets = [char_to_ix[ch] for ch in data[p+1:p+seq_length+1]]

    loss, dWxh, dWhh, dWhy, dbh, dby, hprev = lossFun(inputs, targets, hprev)

    # UPDATE WEIGHTS
    Wxh -= learning_rate * dWxh
    Whh -= learning_rate * dWhh
    Why -= learning_rate * dWhy
    bh  -= learning_rate * dbh
    by  -= learning_rate * dby

    # PRINT EVERY 200 ITERATIONS
    if n % 200 == 0:
        print(f"Iteration {n}/{max_iters}, Loss: {loss:.4f}")
        print("---- SAMPLE ----")
        print(sample(hprev, inputs[0], 200))
        print("----------------")

    p += seq_length

print("Training complete!")

# -----------------------
# INTERACTIVE TEXT GENERATOR
# -----------------------
def generate_text():
    print("\n=== Interactive Text Generator ===")
    prompt = input("Enter starting characters: ")
    seed_ix = char_to_ix.get(prompt[-1], 0)
    h = np.zeros((hidden_size,1))
    generated = sample(h, seed_ix, 200)
    print("\n--- Generated Text ---")
    print(generated)
    print("----------------------")

    # Save output to a file
    with open("output.txt","w") as f:
        f.write(prompt + generated)
    print("Output saved to output.txt")

generate_text()
