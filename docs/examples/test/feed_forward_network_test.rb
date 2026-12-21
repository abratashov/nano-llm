# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../feed_forward_network'

class NeuralNetTest < Minitest::Test
  def test_predicts_xor_after_training
    network = xor_network
    network.train(xor_inputs, xor_targets, epochs: 3_000, learning_rate: 0.1, progress_interval: 3_000)
    predictions = network.predict(xor_inputs).to_a.map { |row| row[0].round }

    assert_equal [0, 1, 1, 0], predictions
  end

  def test_supports_arbitrary_layer_sizes_activations_and_multiple_outputs
    network = configurable_network
    network.train([[0.0, 1.0], [1.0, 0.0]], [[0.0, 1.0], [1.0, 0.0]],
                  epochs: 1, learning_rate: 0.1, progress_interval: 1)
    output = network.predict([[0.0, 1.0]])

    assert_equal [1, 2], [output.row_count, output.column_count]
  end

  def test_supports_softmax_with_categorical_cross_entropy
    network = categorical_network
    network.train([[0.0, 1.0]], [[0.0, 1.0]], epochs: 1, learning_rate: 0.1, progress_interval: 1)

    assert_in_delta 1.0, network.predict([[0.0, 1.0]]).row(0).sum, 1e-10
  end

  def test_rejects_mismatched_categorical_activation_and_loss
    assert_raises(ArgumentError) do
      NeuralNet::Network.new(
        layer_sizes: [2, 3],
        activations: [:sigmoid],
        loss: :categorical_cross_entropy,
        rng: Random.new(42)
      )
    end
  end

  private

  def xor_network
    NeuralNet::Network.new(
      layer_sizes: [2, 4, 1],
      activations: %i[tanh sigmoid],
      loss: :binary_cross_entropy,
      rng: Random.new(42)
    )
  end

  def configurable_network
    NeuralNet::Network.new(
      layer_sizes: [2, 4, 3, 2],
      activations: %i[relu tanh sigmoid],
      loss: :mean_squared_error,
      rng: Random.new(42)
    )
  end

  def categorical_network
    NeuralNet::Network.new(
      layer_sizes: [2, 3, 2],
      activations: %i[tanh softmax],
      loss: :categorical_cross_entropy,
      rng: Random.new(42)
    )
  end

  def xor_inputs
    [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
  end

  def xor_targets
    [[0.0], [1.0], [1.0], [0.0]]
  end
end
