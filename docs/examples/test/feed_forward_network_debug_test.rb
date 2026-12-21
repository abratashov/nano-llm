# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../feed_forward_network'

class NeuralNetDebugTest < Minitest::Test
  def test_debug_prints_only_requested_epochs_but_trains_all_epochs
    _, output = train_network(epochs: 3, learning_rate: 0.1, debug: true, show_epochs_amount: 1)

    assert_debug_epoch(output)
    assert_includes output, 'Total Epochs         = 3'
  end

  def test_debug_does_not_change_training_results
    debug_network, = train_network(epochs: 3, learning_rate: 0.1, debug: true, show_epochs_amount: 1)
    normal_network, = train_network(epochs: 3, learning_rate: 0.1)

    assert_equal normal_network.weights.map(&:to_a), debug_network.weights.map(&:to_a)
    assert_equal normal_network.biases.map(&:to_a), debug_network.biases.map(&:to_a)
  end

  def test_prints_final_model_when_debug_is_disabled
    _, output = train_network(epochs: 1, learning_rate: 0.1)

    refute_includes output, '1. TRAINING DATA'
    assert_includes output, 'FINAL TRAINED MODEL'
    assert_includes output, 'Output layer = sigmoid'
    assert_match(/W\[2\]\s+= \[\[/, output)
    assert_includes output, 'Status               = Trained'
  end

  private

  def assert_debug_epoch(output)
    assert_equal 1, output.scan(%r{^EPOCH \d+ / \d+$}).length
    assert_includes output, 'EPOCH 1 / 3'
    assert_match(/dZ\[1\] = \[\[.+dA\[1\] = \[\[/m, output)
    assert_includes output, 'W[1] = [['
    assert_includes output, '→ [['
  end

  def train_network(**)
    network = NeuralNet::Network.new(
      layer_sizes: [2, 4, 1],
      activations: %i[tanh sigmoid],
      loss: :binary_cross_entropy,
      rng: Random.new(42)
    )
    output, = capture_io { network.train(xor_inputs, xor_targets, **) }
    [network, output]
  end

  def xor_inputs
    [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
  end

  def xor_targets
    [[0.0], [1.0], [1.0], [0.0]]
  end
end
