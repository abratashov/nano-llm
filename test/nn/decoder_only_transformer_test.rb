# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/nn/decoder_only_transformer'

class DecoderOnlyTransformerTest < Minitest::Test
  class Embedding
    def lookup(id) = [id.to_f, 0.5]
  end

  class Position
    def at(position) = [position.to_f, 0.0]
  end

  class IdentityBlock
    def forward(inputs) = inputs
  end

  def build_model
    NanoLLM::DecoderOnlyTransformer.new(vocab_size: 5, embedding_dim: 2,
                                        embedding: Embedding.new, positional_encoding: Position.new,
                                        blocks: [IdentityBlock.new], seed: 42)
  end

  def test_logits_shape
    logits = build_model.forward([1, 2, 3])
    assert_equal 3, logits.length
    assert(logits.all? { |row| row.length == 5 })
  end

  def test_reproducible_head
    assert_equal build_model.forward([1, 2]), build_model.forward([1, 2])
  end

  def test_empty_input_rejected
    assert_raises(ArgumentError) { build_model.forward([]) }
  end

  def test_out_of_range_id_rejected
    assert_raises(ArgumentError) { build_model.forward([5]) }
  end
end
