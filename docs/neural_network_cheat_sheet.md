# Neural Network Cheat Sheet

## Content

- [Basic Neural Network Terms](#basic-neural-network-terms)
- [How It Works](#how-it-works)
- [Gradient Descent Equation](#gradient-descent-equation)
- [Example](#example)
- [Neural Network Arrows Chart](#neural-network-arrows-chart)
- [Core Training Loop](#core-training-loop)
- [Result: Trained Network](#result-trained-network)
- [Calculations](#calculations)

A neural network is a machine learning model inspired by the human brain that learns patterns from data by adjusting connections (weights) between interconnected artificial neurons.

## Sources

- [Neural Networks Explained: What They Are and How to Build One in Python (en)](https://www.freecodecamp.org/news/neural-networks-explained-simply-in-python)
- [Neural networks by 3Blue1Brown (en)](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
- [Скрытый слой (ru)](https://www.youtube.com/@skrytyysloy)

## Basic Neural Network Terms

- **Neuron** — a basic computational unit that receives inputs, processes them, and produces an output.
- **Layer** — a group of neurons. A network consists of an input layer, hidden layers, and an output layer.
- **Weights (W)** — determine how strongly each input influences a neuron.
- **Biases (b)** — additional values that shift a neuron's output.
- **Input (X)** — data provided to the network.
- **Z (weighted sum)** — the sum of inputs multiplied by their weights, plus bias.
- **Activation function** — transforms Z into a neuron's output (e.g. ReLU, sigmoid, tanh).
- **Activation (A)** — the output produced by a neuron or layer.
- **Prediction (Ŷ)** — the network's final output.
- **Loss / Cost (C)** — measures how far the prediction is from the correct answer.
- **Gradient** — indicates how each weight and bias should change to reduce the loss.
- **Learning rate (α)** — controls the size of each parameter update.
- **Epoch** — one complete pass through the training dataset.
- **Batch** — a subset of training examples processed together.

## How It Works

1. **Input:** The network receives training data.
2. **Forward propagation:** Data passes through the layers; neurons calculate weighted sums and activations to produce a prediction.
3. **Loss calculation:** The prediction is compared with the correct answer.
4. **Backpropagation:** The network calculates gradients showing how weights and biases contributed to the error.
5. **Optimization:** Gradient descent adjusts weights and biases to reduce the loss.
6. **Repeat:** The process continues over multiple batches and epochs until the network learns to make better predictions.

## Gradient Descent Equation

θ(t+1) = θ(t) - α × ∇C(θ(t))

θ = [{ W(i), b(i) }]

∇C(θ) = { ∂C/∂W(i), ∂C/∂b(i) }  for all i

∂C/∂W(i) = ∂Z(i)/∂W(i) × ∂A(i)/∂Z(i) × ∂C/∂A(i)

*(Simplified chain rule illustrating how gradients propagate through one path.)*

- `θ` - network parameters (weights and biases).
- `α` - learning rate.
- `∇C` - gradients of the cost function with respect to network parameters.
- `Z(i) = A(i-1) × W(i) + b(i)` - weighted sums before activation.
- `A(i) = activation(Z(i))` - neuron activation.
- `C(A)` - cost (or loss) function calculated from the output layer.

### 1. FORWARD PROPAGATION

A(0) = X

Z(i) = A(i-1) × W(i) + b(i)

Hidden-layer activations:

Aₕ(i) = tanh(Z(i))

Output-layer activations:

Aₒ(i) =
- σ(Z(i)) - sigmoid for binary output.
- softmax(Z(i)) - softmax for multiclass output.

### 2. COST / LOSS CALCULATION

MSE (Mean Squared Error, single output):

C = ∑ᵢ((Yᵢ - Aᵢ(k))²) / E

CCE (Categorical Cross-Entropy):

C = -∑ᵢ∑ⱼ(Yᵢⱼ × log(Aᵢⱼ(k))) / E

BCE (Binary Cross-Entropy, single output):

C = -∑ᵢ(Yᵢ × log(Aᵢ(k)) + (1-Yᵢ) × log(1-Aᵢ(k))) / E

- `k` - index of the final layer.
- `E` - number of training examples.
- `i` - training example index.
- `j` - output class index.

### 3. BACKPROPAGATION

| OUTPUT LAYER (SIGMOID)          | HIDDEN LAYERS (i = k-1..1)    |
|---                              |---:                           |
| dA(k) = ∂C / ∂A(k)              |dA(i) = dZ(i+1) × W(i+1)ᵀ      |
| dZ(k) = dA(k) × σ'(Z(k))        |dZ(i) = dA(i) × tanh'(Z(i))    |
| dW(k) = (A(k-1)ᵀ × dZ(k)) / E   |dW(i) = (A(i-1)ᵀ × dZ(i)) / E  |
| db(k) = ∑ₑ(dZₑ(k)) / E          |db(i) = ∑ₑ(dZₑ(i)) / E         |

- `k` - index of the final layer.
- `e` - training example index.

**Note:** For sigmoid + BCE or softmax + CCE, the output-layer derivative simplifies to:

dZ(k) = A(k) - Y

The general formula `dZ(k) = dA(k) × σ'(Z(k))` applies to sigmoid output with a general loss.

### 4. OPTIMIZATION - GRADIENT DESCENT

W(i, t+1) = W(i, t) - α × dW(i, t)

b(i, t+1) = b(i, t) - α × db(i, t)

- `i` - layer index.
- `t` - optimization step (iteration).
- `α` - learning rate.

After this step, the network starts the next iteration using the same dataset (batch GD), the next mini-batch (mini-batch GD), or another training example (SGD).

## Example

Neural network that predicts the XOR operation using 2 input neurons.

```rb
# TRAINING DATA

X = [[0.000000, 0.000000],
     [0.000000, 1.000000],
     [1.000000, 0.000000],
     [1.000000, 1.000000]]

Y = [[0.000000],
     [1.000000],
     [1.000000],
     [0.000000]]

ARCHITECTURE = {
  name: "Neural Network - XOR",
  input: 2,           # 2 neurons
  hidden_layers: [4], # one layer with 4 neurons
  output: 1           # 1 neuron
}
```

### Neural Network Arrows Chart

X → W1 → Z1 → tanh → A1 → W2 → Z2 → sigmoid → Ŷ → Loss

X = E × N is a dimension of input matrix:
- E — number of examples (rows)
- N — number of input neurons (columns)

```txt
Input                     Hidden Layer                        Output

                       (2)    A1                   (4)     A2 = Ŷ
                      tanh ↗  ↓                  sigmoid ↗       ↓      (5)
                   Z1         ×(3)      →      Z2               - → C(loss) → dA2
                   ↑          ↑                                 ↑              ↓
  [X]            → × ←  [W1]  [W2]                              [Y]            ↓
                  (1)                                                          ↓
  1..M ← dW1/db1 ← dZ1    ←   dA1 ← dW2/db2 ← dZ2  ←  ←  ←  ←  ←  ←  ←  ←  ←  ←
          (10)     (9)        (8)     (7)     (6)
```

### Core Training Loop

```rb
# Initialize data

X[4 × 2]
Y[4 × 1]

W1[2 × 4], b1[1 × 4] = RAND()
W2[4 × 1], b2[1 × 1] = RAND()

# Main training loop (pseudocode)

EPOCHS.each do |_|
  # 1. Forward propagation

  Z1[4 × 4] = X[4 × 2] × W1[2 × 4] + b1[1 × 4]
  A1[4 × 4] = tanh(Z1)

  Z2[4 × 1] = A1[4 × 4] × W2[4 × 1] + b2[1 × 1]
  A2[4 × 1] = sigmoid(Z2)

  Ŷ = A2

  # 2. Cost / Loss calculation (Binary Cross-Entropy)

  C = -Sum[1..E](Y[i] * log(A2[i]) +
                  (1 - Y[i]) * log(1 - A2[i])) / E

  # 3. Backpropagation

  # Output layer

  dA2[4 × 1] = -Y / A2 + (1 - Y) / (1 - A2) # dC/dA2

  # Simplified derivative for sigmoid + BCE
  # dC/dZ2 = dC/dA2 × dA2/dZ2
  dZ2[4 × 1] = A2 - Y # dC/dZ2

  dW2[4 × 1] = (A1ᵀ[4 × 4] × dZ2[4 × 1]) / E
  db2[1 × 1] = Sum(dZ2[4 × 1]) / E

  # Hidden layer

  dA1[4 × 4] = dZ2[4 × 1] × W2ᵀ[1 × 4]

  dZ1[4 × 4] = dA1 × (1 - A1²) # dA1 × tanh'(Z1)

  dW1[2 × 4] = (Xᵀ[2 × 4] × dZ1[4 × 4]) / E
  db1[1 × 4] = Sum(dZ1[4 × 4]) / E

  # 4. Optimization - Gradient Descent

  W1[2 × 4] = W1[2 × 4] - α * dW1[2 × 4]
  b1[1 × 4] = b1[1 × 4] - α * db1[1 × 4]

  W2[4 × 1] = W2[4 × 1] - α * dW2[4 × 1]
  b2[1 × 1] = b2[1 × 1] - α * db2[1 × 1]
end
```

- `E` - number of training examples (4).
- `A1ᵀ` - transposed hidden-layer activation matrix.
- `dZ2` - output-layer gradient.
- `dZ1` - hidden-layer gradient.
- `dW` and `db` - gradients of weights and biases.
- `α` - learning rate.

### Result: Trained Network

After training, we obtain a set of weight matrices and bias vectors `(W(i), b(i))`. These parameters constitute the trained neural network model.

The model predicts an output for new input data.

The symbolic equation for the whole neural network's forward pass is:

`Ŷ = f(X, θ)`

- `X` — input data.
- `θ` — all network parameters (weights and biases).
- `f` — the neural network's sequence of transformations.
- `Ŷ` — predicted output.

```rb
def prediction(input, w, b)
  a = Array.new
  a[0] = input

  (1..k).each do |i|
    a[i] = activate(a[i-1] * w[i] + b[i], layer: i)
  end

  a[k]
end
```

- `activate` - selects the activation function appropriate for each layer (e.g. tanh for hidden layers and sigmoid for the classification output).
- `a[i]` - output activations of layer `i`.

The final output depends on the network architecture, learned parameters, and activation functions.

### Calculations

```rb
$ ruby neural_network_xor.rb

════════════════════════════════════════════════════
EPOCH 1 / 10000
════════════════════════════════════════════════════

1. TRAINING DATA
   X = [[0.000000, 0.000000], [0.000000, 1.000000], [1.000000, 0.000000], [1.000000, 1.000000]]
   Y = [[0.000000], [1.000000], [1.000000], [0.000000]]

2. FORWARD PROPAGATION
   Activation functions:
     Hidden layer = tanh
     Output layer = sigmoid
   W[1] = [[0.922700, -1.320869, 0.324370, 0.230689], [-0.353049, 0.200323, 0.443116, 0.257420]]
   b[1] = [[0.000000, 0.000000, 0.000000, 0.000000]]
   Z[1] = [[0.000000, 0.000000, 0.000000, 0.000000], [-0.353049, 0.200323, 0.443116, 0.257420], [0.922700, -1.320869, 0.324370, 0.230689], [0.569650, -1.120546, 0.767486, 0.488109]]
   A[1] = [[0.000000, 0.000000, 0.000000, 0.000000], [-0.339077, 0.197686, 0.416224, 0.251881], [0.727172, -0.867000, 0.313453, 0.226682], [0.515102, -0.807759, 0.645465, 0.452714]]
   W[2] = [[-0.841484], [-0.272434], [0.880315], [-0.555053]]
   b[2] = [[0.000000]]
   Z[2] = [[0.000000], [0.458073], [-0.225586], [0.103543]]
   A[2] = [[0.500000], [0.612557], [0.443841], [0.525863]]
   Ŷ = [[0.500000], [0.612557], [0.443841], [0.525863]]

3. LOSS
   Y        = [[0.000000], [1.000000], [1.000000], [0.000000]]
   Ŷ        = [[0.500000], [0.612557], [0.443841], [0.525863]]
   Loss     = 0.685452

4. BACKPROPAGATION
   dZ[1] = [[-0.420742, -0.136217, 0.440158, -0.277526], [0.288543, 0.101428, -0.281984, 0.201408], [0.220531, 0.037623, -0.441491, 0.292835], [-0.325095, -0.049788, 0.270059, -0.232060]]
   dA[1] = [[-0.420742, -0.136217, 0.440158, -0.277526], [0.326027, 0.105553, -0.341072, 0.215051], [0.467998, 0.151517, -0.489595, 0.308697], [-0.442505, -0.143263, 0.462925, -0.291881]]
   dW[1] = [[-0.026141, -0.003041, -0.042858, 0.015194], [-0.009138, 0.012910, -0.002981, -0.007663]]
   db[1] = [[-0.059191, -0.011738, -0.003315, -0.003836]]
   dZ[2] = [[0.500000], [-0.387443], [-0.556159], [0.525863]]
   dA[2] = [[2.000000], [-1.632501], [-2.253057], [2.109094]]
   dW[2] = [[-0.000544], [-0.004793], [0.000958], [0.003601]]
   db[2] = [[0.020565]]

5. OPTIMIZATION
   α = 0.100000
   W[1] = [[0.922700, -1.320869, 0.324370, 0.230689], [-0.353049, 0.200323, 0.443116, 0.257420]] → [[0.925314, -1.320565, 0.328655, 0.229169], [-0.352135, 0.199032, 0.443415, 0.258187]]
   b[1] = [[0.000000, 0.000000, 0.000000, 0.000000]] → [[0.005919, 0.001174, 0.000331, 0.000384]]
   W[2] = [[-0.841484], [-0.272434], [0.880315], [-0.555053]] → [[-0.841429], [-0.271955], [0.880219], [-0.555413]]
   b[2] = [[0.000000]] → [[-0.002057]]

6. EPOCH SUMMARY
   Loss    = 0.685452
   Status = Training

════════════════════════════════════════════════════
Epoch 1 / 10000, Loss: 0.685452

════════════════════════════════════════════════════
EPOCH 2 / 10000
════════════════════════════════════════════════════

1. TRAINING DATA
   X = [[0.000000, 0.000000], [0.000000, 1.000000], [1.000000, 0.000000], [1.000000, 1.000000]]
   Y = [[0.000000], [1.000000], [1.000000], [0.000000]]

2. FORWARD PROPAGATION
   Activation functions:
     Hidden layer = tanh
     Output layer = sigmoid
   W[1] = [[0.925314, -1.320565, 0.328655, 0.229169], [-0.352135, 0.199032, 0.443415, 0.258187]]
   b[1] = [[0.005919, 0.001174, 0.000331, 0.000384]]
   Z[1] = [[0.005919, 0.001174, 0.000331, 0.000384], [-0.346216, 0.200206, 0.443746, 0.258570], [0.931233, -1.319391, 0.328987, 0.229553], [0.579097, -1.120359, 0.772401, 0.487739]]
   A[1] = [[0.005919, 0.001174, 0.000331, 0.000384], [-0.333016, 0.197573, 0.416745, 0.252958], [0.731168, -0.866632, 0.317610, 0.225604], [0.522009, -0.807694, 0.648324, 0.452420]]
   W[2] = [[-0.841429], [-0.271955], [0.880219], [-0.555413]]
   b[2] = [[-0.002057]]
   Z[2] = [[-0.007277], [0.450752], [-0.227335], [0.097753]]
   A[2] = [[0.498181], [0.610818], [0.443410], [0.524419]]
   Ŷ = [[0.498181], [0.610818], [0.443410], [0.524419]]

3. LOSS
   Y        = [[0.000000], [1.000000], [1.000000], [0.000000]]
   Ŷ        = [[0.498181], [0.610818], [0.443410], [0.524419]]
   Loss     = 0.684737

4. BACKPROPAGATION
   dZ[1] = [[-0.419169, -0.135482, 0.438508, -0.276696], [0.291153, 0.101708, -0.283070, 0.202325], [0.217958, 0.037683, -0.440500, 0.293403], [-0.321020, -0.049578, 0.267581, -0.231651]]
   dA[1] = [[-0.419184, -0.135483, 0.438508, -0.276696], [0.327469, 0.105840, -0.342565, 0.216157], [0.468331, 0.151367, -0.489921, 0.309137], [-0.441261, -0.142618, 0.461604, -0.291269]]
   dW[1] = [[-0.025766, -0.002974, -0.043230, 0.015438], [-0.007467, 0.013032, -0.003872, -0.007331]]
   db[1] = [[-0.057770, -0.011417, -0.004370, -0.003155]]
   dZ[2] = [[0.498181], [-0.389182], [-0.556590], [0.524419]]
   dA[2] = [[1.992749], [-1.637149], [-2.255250], [2.102690]]
   dW[2] = [[-0.000164], [-0.004379], [0.000298], [0.003358]]
   db[2] = [[0.019207]]

5. OPTIMIZATION
   α = 0.100000
   W[1] = [[0.925314, -1.320565, 0.328655, 0.229169], [-0.352135, 0.199032, 0.443415, 0.258187]] → [[0.927890, -1.320267, 0.332978, 0.227625], [-0.351389, 0.197729, 0.443802, 0.258920]]
   b[1] = [[0.005919, 0.001174, 0.000331, 0.000384]] → [[0.011696, 0.002316, 0.000768, 0.000699]]
   W[2] = [[-0.841429], [-0.271955], [0.880219], [-0.555413]] → [[-0.841413], [-0.271517], [0.880190], [-0.555748]]
   b[2] = [[-0.002057]] → [[-0.003977]]

6. EPOCH SUMMARY
   Loss    = 0.684737
   Status = Training
...
```
