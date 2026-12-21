# Neural Networks Workshop

## Content

- [Workshop Overview](#neural-networks-workshop)
- [Debugging the Ruby Feed-Forward Example](#debugging-the-ruby-feed-forward-example)
- [Online Tools](#online-tools)

[Neural Networks Explained: What They Are and How to Build One in Python (en)](https://www.freecodecamp.org/news/neural-networks-explained-simply-in-python)

- [x] 1. What Is a Neural Network?
  - Study hours are important, and previous scores are slightly more important.
  - weights determine how strongly different inputs affect its predictions

- [x] 2. Why Are They Called Neural Networks?
  - Artificial neural networks are not artificial brains.

- [x] 3. The Three Main Parts of a Neural Network
  - Input Layer, Hidden Layer(s), Output Layer.
  - Neural networks work with numbers.
  - A network can have one hidden layer or many hidden layers.
  - When a network has many layers, we often call it a deep neural network.

- [x] 4. What Is a Neuron?
  - Suppose our neuron receives three inputs: x₁ x₂ x₃
  - Each input has a corresponding weight: w₁ w₂ w₃
  - The neuron multiplies each input by its weight and adds the results together.
  - It also adds something called a bias: z = x₁w₁ + x₂w₂ + x₃w₃ + b

- [x] 5. What Is a Weight?
  - A weight controls how strongly an input affects a neuron.
  - Weight is like a volume knob.
  - A large positive weight gives an input a stronger positive influence.
  - A large negative weight gives an input a stronger negative influence.

- [x] 6. What Is a Bias?
  - It gives the neuron more flexibility.
  - The network learns the bias during training just like it learns the weights.

- [x] 7. Why Do We Need Activation Functions?
  - An activation function takes the neuron's calculated value and transforms it.
  - One common activation function is ReLU. ReLU stands for Rectified Linear Unit: ReLU(x) = max(0, x).
  - It allows neural networks with multiple layers to learn more complicated patterns.

- [x] 8. Building Our First Neuron in Python

```py
import numpy as np

x = np.array([2, 3, 4])
weights = np.array([0.5, 0.2, 0.8])
bias = 1

z = np.dot(x, weights) + bias
output = np.maximum(0, z)

print(output)
```

- [x] 9. From One Neuron to a Layer
  - We can connect several neurons together.
  - Every neuron in one layer can send its output to neurons in the next layer.

- [x] 10. How Does a Neural Network Actually Learn?
  - Weights are usually initialized to small random values.
  - Then it goes through a cycle:
    1. Make a prediction
      ↓
    2. Compare prediction with correct answer
      ↓
    3. Measure the error
      ↓
    4. Figure out how to change the weights
      ↓
    5. Update the weights
      ↓
    6. Try again
  - Network gradually adjusts its parameters to make better predictions on the training data.

- [x] 11. Predictions and Loss
  - A loss function takes the prediction and the correct answer and produces a number representing the model's error.
  - Loss = (prediction - actual)²
  - Different problems use different loss functions.
  - For binary classification, binary cross-entropy is commonly used.

- [x] 12. What Are Gradients?
  - A gradient tells us how changing a parameter would affect the loss.
  - We want to reduce the loss.
  - It tells us which direction the parameters should move.

- [x] 13. What Is Gradient Descent?
  - Gradient descent is the process of using gradients to adjust the network's parameters.
  - new weight = old weight - learning rate × gradient
  - The learning rate controls how large the update is: learning_rate = 0.01
  - It should be not too big and not too small.

- [x] 14. What Is Backpropagation?
  - Backpropagation calculates how the parameters contributed to the error.
  - Gradient descent uses that information to update them: Loss → Output → Hidden Layer → Input.

- [x] 15. The Complete Learning Cycle
  - One complete pass through the training data is often called an epoch: Epoch 1 → Loss: 0.82 ... Epoch 5 → Loss: 0.18

- [x] 16. Let's Build a Neural Network From Scratch
  - Our network will learn a classic machine learning problem called XOR.
  - Our training data will therefore be: [[0, 0], [0, 1], [1, 0], [1, 1]]
  - And the correct answers are: [[0], [1], [1], [0]]

- [x] 17. Understanding the Network Architecture
  - 2 input neurons => 4 hidden neurons => 1 output neuron

- [x] 18. Setting Up the Data
  - x = [[0, 0], [0, 1], [1, 0], [1, 1]]
  - y = [[0], [1], [1], [0]]

- [x] 19. Creating the Weights and Biases
  - w1 = np.random.randn(2, 4) => 2 × 4 = 8
  - b1 = np.zeros((1, 4))
  - w2 = np.random.randn(4, 1) => 4 × 1 = 4
  - b2 = np.zeros((1, 1))

- [x] 20. The Sigmoid Function
  - Sigmoid function normalises value between 0 and 1: sigmoid(x) = 1 / (1 + e⁻ˣ)

- [x] 21. Forward Propagation
  - Send the data through the network: z1 = x × w1 + b1
  - Tanh activation function converts its input into values between -1 and 1: a1 = np.tanh(z1)
  - Calculate the output layer: z2 = a1 @ W2 + b2
  - And then calculate predictions: a2 = sigmoid(z2)

- [x] 22. Calculating the Loss
  - For binary classification, we'll use binary cross-entropy: Loss = -mean(y × log(prediction) + (1 - y) × log(1 - prediction) )
  - It prevents problems if a2 gets extremely close to 0 or 1, because taking the logarithm of exactly zero isn't valid.
  - loss = -np.mean(y * np.log(a2 + 1e-8) + (1 - y) * np.log(1 - a2 + 1e-8) )

- [x] 23. Backpropagation in Code
  - Calculate the gradients:
    - It gives us the gradient of the loss with respect to the output layer: dz2 = a2 - y
    - It calculates the gradient for W2: dW2 = (a1.T @ dz2) / len(X)
    - It calculates the average gradient for the output bias: db2 = np.mean(dz2, axis=0, keepdims=True)
    - It sends the gradient information backward from the output layer toward the hidden layer: da1 = dz2 @ W2.T
    - It tells us how the hidden layer's pre-activation values affected the loss: dz1 = da1 * (1 - a1 ** 2)
    - Calculate the gradients for the first layer's weights dW1 = (X.T @ dz1) / len(X)
    - And the hidden-layer biases: db1 = np.mean(dz1, axis=0, keepdims=True)

- [x] 24. Updating the Weights
  - This updates the second layer's weights: W2 -= learning_rate * dW2
  - Updates the output bias: b2 -= learning_rate * db2
  - Updates the first layer's weights: W1 -= learning_rate * dW1
  - Updates the hidden-layer biases: b1 -= learning_rate * db1

- [x] 25. The Complete NumPy Neural Network

```py
import numpy as np

# 1. Training data

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([
    [0],
    [1],
    [1],
    [0]
])

# 2. Initialize parameters

np.random.seed(42)

W1 = np.random.randn(2, 4)
b1 = np.zeros((1, 4))

W2 = np.random.randn(4, 1)
b2 = np.zeros((1, 1))

learning_rate = 0.1

# 3. Activation functions

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# 4. Training

for epoch in range(10000):

    # Forward propagation

    z1 = X @ W1 + b1
    a1 = np.tanh(z1)

    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)

    # Calculate loss

    loss = -np.mean(
        y * np.log(a2 + 1e-8) +
        (1 - y) * np.log(1 - a2 + 1e-8)
    )

    # Backpropagation

    dz2 = a2 - y

    dW2 = (a1.T @ dz2) / len(X)
    db2 = np.mean(dz2, axis=0, keepdims=True)

    da1 = dz2 @ W2.T

    dz1 = da1 * (1 - a1**2)

    dW1 = (X.T @ dz1) / len(X)
    db1 = np.mean(dz1, axis=0, keepdims=True)

    # Update parameters

    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    # Display progress

    if epoch % 1000 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.4f}")
```

- [x] 26. Testing the Network

```py
z1 = X @ W1 + b1
a1 = np.tanh(z1)

z2 = a1 @ W2 + b2
predictions = sigmoid(z2)

print(predictions)

classes = (predictions >= 0.5).astype(int)

print(classes)
# => [[0], [1], [1], [0]]
```

- [x] 27. Why Did We Need a Hidden Layer?
  - The hidden layer gives the network additional transformations that allow it to learn the more complicated relationship.

- [x] 28. What Happens in a Larger Neural Network?
  - Modern neural networks can have millions, billions, or even more parameters.
  - The size of the network changes dramatically, but the basic training idea remains
    - Input => Calculations => Prediction => Loss => Gradients => Parameter Updates

- [x] 29. Do You Have to Build Neural Networks From Scratch?
  - Some commonly used Python libraries include: NumPy, PyTorch, TensorFlow, Keras, scikit-learn

- [x] 30. Building the Same Network With PyTorch
```py
# pip install torch

import torch
import torch.nn as nn

model = nn.Sequential(
  nn.Linear(2, 4),
  nn.Tanh(),
  nn.Linear(4, 1),
  nn.Sigmoid()
)
```
- [x] 31. Training the Network With PyTorch

```py
x = torch.tensor([ [0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = torch.tensor([ [0.], [1.], [1.], [0.] ])

loss_function = nn.BCELoss() # calculates binary cross-entropy loss

# Adam is an optimization algorithm that updates the model's parameters during training
optimizer = torch.optim.Adam(
  model.parameters(), # tells the optimizer which values it should update.
  lr=0.01) # sets the learning rate

for epoch in range(5000):
    predictions = model(x) # sends the training data through the network
    loss = loss_function(predictions, y) # compares the predictions with the correct answers
    optimizer.zero_grad() # clears gradients from the previous training step
    loss.backward() # calculates the gradients automatically using backpropagation
    optimizer.step() # uses those gradients to update the model's parameters

    if epoch % 500 == 0:
        print(
            f"Epoch {epoch}, Loss: {loss.item():.4f}"
        )
```
- [x] 32. NumPy vs. PyTorch
  - With PyTorch, we can write the same general idea in much less code because the framework handles many of those calculations.

- [x] 33. What Is Deep Learning?
  - Deep learning is a part of machine learning that uses neural networks with multiple layers

- [x] 34. Where Are Neural Networks Used?
  - Computer Vision - image classification and object detection.
  - Natural Language Processing - generating text.
  - Speech Recognition
  - Recommendation Systems
  - Generative AI: generate text, images, audio, code, video, and much more.

- [x] 35. The Whole Process in One Picture
  - Data => Neural Network => Prediction => Loss => Backpropagation => Update Parameters => Repeat

- [x] 36. The Most Important Ideas to Remember
  - Inputs: x₁, x₂, x₃...
  - Weights: w₁, w₂, w₃...
  - Biases: b
  - Activation Functions: ReLU, Tanh, Sigmoid
  - Forward Propagation: Input → Hidden Layers → Output
  - Loss
  - Backpropagation
  - Gradient Descent
  - Entire learning process: Predict => Measure Error => Calculate Gradients => Update Parameters => Repeat

- [x] 37. What Should You Learn Next?
  - Python
  - NumPy
  - Basic Linear Algebra
  - Probability & Statistics
  - Machine Learning Basics
  - Neural Networks
  - PyTorch
  - Deep Learning
  - Computer Vision / NLP / Generative AI

- [x] Final Takeaway

## Debugging the Ruby Feed-Forward Example

The standalone implementation in [`examples/feed_forward_network.rb`](./examples/feed_forward_network.rb)
can print its intermediate training calculations:

```ruby
network.train(
  inputs,
  targets,
  epochs: 10_000,
  learning_rate: 0.1,
  debug: true,
  show_epochs_amount: 5
)
```

`debug` defaults to `false`. When enabled, `show_epochs_amount` limits detailed
epoch blocks to the first requested number; it does not limit training. The
final trained model summary is printed after training regardless of `debug`.

## Online Tools

Neural Network Visualizer
https://www.nn-visual.com

A Neural Network Playground
https://playground.tensorflow.org

Neural Network Diagram Generator
https://conceptviz.app/tools/neural-network-diagram-generator

GeoGebra Graphing Calculator
https://www.geogebra.org/graphing?lang=en
