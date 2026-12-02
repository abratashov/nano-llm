# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/nn/transformer_block'

class TransformerBlockTest < Minitest::Test
  class Identity
    def forward(inputs) = inputs.map(&:dup)
  end

  class Zero
    def forward(inputs) = inputs.map { |row| Array.new(row.length, 0.0) }
  end

  class Scale
    def initialize(factor) = (@factor = factor)
    def forward(inputs) = inputs.map { |row| row.map { |value| value * @factor } }
  end

  def build_block(attention: Identity.new, feed_forward: Identity.new)
    NanoLLM::TransformerBlock.new(embedding_dim: 2, attention: attention, feed_forward: feed_forward)
  end

  def test_output_shape_is_preserved
    output = build_block.forward([[1.0, 2.0], [3.0, 4.0]])
    assert_equal 2, output.length
    assert(output.all? { |row| row.length == 2 })
  end

  def test_identity_components_keep_residual_path
    output = build_block(attention: Zero.new, feed_forward: Zero.new).forward([[1.0, 2.0]])
    assert_equal [[1.0, 2.0]], output
  end

  def test_components_are_called_with_normalized_input
    attention = Scale.new(0.0)
    feed_forward = Scale.new(0.0)
    output = build_block(attention: attention, feed_forward: feed_forward).forward([[1.0, 2.0]])
    assert_equal [[1.0, 2.0]], output
  end

  def test_rejects_wrong_input_dimension
    assert_raises(ArgumentError) { build_block.forward([[1.0]]) }
  end

  def test_rejects_invalid_attention_output
    bad_attention = Object.new
    def bad_attention.forward(_inputs) = [[1.0]]
    assert_raises(ArgumentError) { build_block(attention: bad_attention).forward([[1.0, 2.0]]) }
  end

  def test_rejects_invalid_feed_forward_output
    bad_ff = Object.new
    def bad_ff.forward(_inputs) = [[1.0]]
    assert_raises(ArgumentError) { build_block(feed_forward: bad_ff).forward([[1.0, 2.0]]) }
  end
end
