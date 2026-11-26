require "minitest/autorun"
require_relative "../lib/transformer_block"
require_relative "../lib/multi_head_attention"
require_relative "../lib/feed_forward"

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
    assert_equal [2, 4], [result[:input_gradient].length, result[:input_gradient][0].length]
    assert result.key?(:attention_gradients)
    assert result.key?(:feed_forward_gradients)
    assert_equal 4, result[:norm1_gradients][:gamma_gradient].length
    assert_equal 4, result[:norm2_gradients][:beta_gradient].length
  end

  def test_input_gradient_matches_finite_difference
    @block.forward(@inputs)
    analytical = @block.backward(@inputs, @upstream)[:input_gradient]
    eps = 1e-6
    numerical = @inputs.each_with_index.map do |row, i|
      row.each_with_index.map do |v, j|
        plus = @inputs.map(&:dup); minus = @inputs.map(&:dup)
        plus[i][j] = v + eps; minus[i][j] = v - eps
        (objective(plus) - objective(minus)) / (2 * eps)
      end
    end
    analytical.each_index do |i|
      analytical[i].each_index { |j| assert_in_delta numerical[i][j], analytical[i][j], 2e-5 }
    end
  end

  def test_backward_requires_forward
    assert_raises(ArgumentError) { @block.backward(@inputs, @upstream) }
  end
end
