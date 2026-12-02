# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/nn/transformer_block'
require_relative '../../lib/nn/multi_head_attention'
require_relative '../../lib/nn/feed_forward'

class TransformerBlockBackpropTest < Minitest::Test
  def setup
    attention = NanoLLM::MultiHeadAttention.new(embedding_dim: 4, num_heads: 2, seed: 3)
    ffn = NanoLLM::FeedForward.new(input_dim: 4, hidden_dim: 6, seed: 4)
    @block = NanoLLM::TransformerBlock.new(embedding_dim: 4, attention: attention, feed_forward: ffn)
    @inputs = [[0.2, -0.1, 0.4, 0.3], [0.3, 0.5, -0.2, 0.1]]
    @upstream = [[0.1, -0.3, 0.2, 0.15], [-0.2, 0.4, 0.3, -0.1]]
  end

  def objective(inputs)
    output = @block.forward(inputs)
    output.each_index.sum { |i| output[i].each_index.sum { |j| output[i][j] * @upstream[i][j] } }
  end

  def test_backward_shapes_and_component_gradients
    @block.forward(@inputs)
    result = @block.backward(@inputs, @upstream)
    assert_component_gradients(result)
  end

  def assert_component_gradients(result)
    assert_equal [2, 4], [result[:input_gradient].length, result[:input_gradient][0].length]
    assert result.key?(:attention_gradients)
    assert result.key?(:feed_forward_gradients)
    assert_norm_gradients(result)
  end

  def assert_norm_gradients(result)
    assert_equal 4, result[:norm1_gradients][:gamma_gradient].length
    assert_equal 4, result[:norm2_gradients][:beta_gradient].length
  end

  def test_input_gradient_matches_finite_difference
    @block.forward(@inputs)
    analytical = @block.backward(@inputs, @upstream)[:input_gradient]
    assert_input_gradients(analytical, numerical_input_gradients)
  end

  def numerical_input_gradients
    @inputs.each_with_index.map do |row, i|
      row.each_index.map { |j| numerical_input_gradient(i, j) }
    end
  end

  def numerical_input_gradient(row, column)
    epsilon = 1e-6
    plus = @inputs.map(&:dup)
    minus = @inputs.map(&:dup)
    plus[row][column] += epsilon
    minus[row][column] -= epsilon
    (objective(plus) - objective(minus)) / (2 * epsilon)
  end

  def assert_input_gradients(analytical, numerical)
    analytical.each_index do |i|
      analytical[i].each_index { |j| assert_in_delta numerical[i][j], analytical[i][j], 2e-5 }
    end
  end

  def test_backward_requires_forward
    assert_raises(ArgumentError) { @block.backward(@inputs, @upstream) }
  end
end
