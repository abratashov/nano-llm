# frozen_string_literal: true

require 'minitest/autorun'
require 'tmpdir'
require_relative '../../lib/runtime/checkpoint'
require_relative '../../lib/nn/embedding'
require_relative '../../lib/nn/positional_encoding'
require_relative '../../lib/nn/multi_head_attention'
require_relative '../../lib/nn/feed_forward'
require_relative '../../lib/nn/transformer_block'
require_relative '../../lib/nn/decoder_only_transformer'

class CheckpointTest < Minitest::Test
  def build_model(seed: 42)
    dim = 4
    embedding = NanoLLM::Embedding.new(vocab_size: 7, embedding_dim: dim, seed: seed)
    position = NanoLLM::PositionalEncoding.new(embedding_dim: dim, max_length: 8)
    attention = NanoLLM::MultiHeadAttention.new(embedding_dim: dim, num_heads: 2, seed: seed + 1)
    feed_forward = NanoLLM::FeedForward.new(input_dim: dim, hidden_dim: 8, seed: seed + 2)
    block = NanoLLM::TransformerBlock.new(embedding_dim: dim, attention: attention, feed_forward: feed_forward)
    NanoLLM::DecoderOnlyTransformer.new(vocab_size: 7, embedding_dim: dim, embedding: embedding,
                                        positional_encoding: position, blocks: [block], seed: seed + 3)
  end

  def test_save_and_restore_produces_identical_logits
    original = build_model
    expected = original.forward([1, 2, 3])
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'model.json')
      NanoLLM::Checkpoint.save(path, model: original, metadata: { epoch: 4 })
      restored = build_model(seed: 100)
      metadata = NanoLLM::Checkpoint.load(path, model: restored)
      assert_equal({ epoch: 4 }, metadata)
      assert_equal expected, restored.forward([1, 2, 3])
    end
  end

  def test_rejects_shape_mismatch
    model = build_model
    bad = model.parameters
    bad[:embedding] = []
    assert_raises(ArgumentError) { model.load_parameters!(bad) }
  end

  def test_rejects_corrupt_file
    model = build_model
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'bad.json')
      File.write(path, 'not json')
      assert_raises(ArgumentError) { NanoLLM::Checkpoint.load(path, model: model) }
    end
  end
end
