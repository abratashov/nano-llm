# frozen_string_literal: true

require 'minitest/autorun'
require_relative '../../lib/nn/embedding'
require_relative '../../lib/nn/positional_encoding'
require_relative '../../lib/nn/multi_head_attention'
require_relative '../../lib/nn/feed_forward'
require_relative '../../lib/nn/transformer_block'
require_relative '../../lib/nn/decoder_only_transformer'
require_relative '../../lib/training/language_model_loss'
require_relative '../../lib/training/sgd'
require_relative '../../lib/training/trainer'

class TrainerIntegrationTest < Minitest::Test
  def build_model
    dim = 4
    embedding = NanoLLM::Embedding.new(vocab_size: 7, embedding_dim: dim, seed: 1)
    build_transformer(embedding, dim)
  end

  def build_transformer(embedding, dim)
    NanoLLM::DecoderOnlyTransformer.new(
      vocab_size: 7,
      embedding_dim: dim,
      embedding: embedding,
      positional_encoding: NanoLLM::PositionalEncoding.new(embedding_dim: dim, max_length: 8),
      blocks: [build_block(dim)],
      seed: 4
    )
  end

  def build_block(dim)
    attention = NanoLLM::MultiHeadAttention.new(embedding_dim: dim, num_heads: 2, seed: 2)
    ffn = NanoLLM::FeedForward.new(input_dim: dim, hidden_dim: 8, seed: 3)
    NanoLLM::TransformerBlock.new(embedding_dim: dim, attention: attention, feed_forward: ffn)
  end

  def test_training_updates_parameters_and_records_losses
    model = build_model
    before = Marshal.load(Marshal.dump(model.parameters))
    history = training_history(model)
    refute_equal before, model.parameters
    assert_training_history(history)
  end

  def training_history(model)
    trainer = NanoLLM::Trainer.new(
      model: model, loss_function: NanoLLM::LanguageModelLoss.new,
      optimizer: NanoLLM::SGD.new(learning_rate: 0.02), epochs: 3
    )
    trainer.fit([[1, 2, 3], [2, 3, 4]], validation_sequences: [[3, 4, 5]])
  end

  def assert_training_history(history)
    assert_equal 3, history.length
    assert_loss_history(history)
    assert_gradient_history(history)
    assert_learning_rate_history(history)
  end

  def assert_loss_history(history)
    assert(history.all? { |item| item[:loss].finite? && item[:loss].positive? })
    assert(history.all? { |item| item[:validation_loss].finite? })
  end

  def assert_gradient_history(history)
    assert(history.all? { |item| item[:gradient_norm].finite? && item[:gradient_norm].positive? })
    assert(history.all? { |item| item[:max_gradient_norm] >= item[:gradient_norm] })
  end

  def assert_learning_rate_history(history)
    assert(history.all? { |item| item[:learning_rate].to_f.between?(0.019, 0.021) })
  end

  def test_full_model_backward_returns_parameter_gradient_tree
    model = build_model
    logits = model.forward([1, 2, 3])
    loss = NanoLLM::LanguageModelLoss.new
    gradients = model.backward(loss.backward(logits, [1, 2, 3]))
    assert_gradient_tree(model, gradients)
  end

  def assert_gradient_tree(model, gradients)
    assert_equal model.parameters.keys.sort, gradients.keys.sort
    assert_equal [7, 4], [gradients[:embedding].length, gradients[:embedding].first.length]
  end
end
