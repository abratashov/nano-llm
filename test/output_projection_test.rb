require "minitest/autorun"
require_relative "../lib/decoder_only_transformer"

class OutputProjectionTest < Minitest::Test
  class Embedding
    def lookup(id) [id.to_f, 0.5] end
  end
  class Position
    def at(position) [position.to_f, 0.0] end
  end
  class IdentityBlock
    def forward(inputs) inputs end
  end

  def build_model
    NanoLLM::DecoderOnlyTransformer.new(vocab_size: 5, embedding_dim: 2,
      embedding: Embedding.new, positional_encoding: Position.new,
      blocks: [IdentityBlock.new], seed: 42)
  end

  def test_backward_returns_projection_gradients
    model = build_model
    logits = model.forward([1, 2])
    grad = Array.new(logits.length) { Array.new(5, 0.1) }
    result = model.backward(grad)
    assert_equal 2, result[:input_gradient].length
    assert_equal 2, result[:weight_gradient].length
    assert_equal 5, result[:weight_gradient].first.length
    assert_equal 5, result[:bias_gradient].length
  end

  def test_backward_before_forward_rejected
    assert_raises(ArgumentError) { build_model.backward([[0.0] * 5]) }
  end

  def test_invalid_gradient_shape_rejected
    model = build_model
    model.forward([1, 2])
    assert_raises(ArgumentError) { model.backward([[0.0] * 4, [0.0] * 4]) }
  end
end
