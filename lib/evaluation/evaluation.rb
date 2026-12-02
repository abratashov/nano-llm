# frozen_string_literal: true

module NanoLLM
  module EvaluationAccuracy
    module_function

    def counts(logits, tokens, target_mask)
      correct_targets = 0
      target_count = 0
      (0...(tokens.length - 1)).each do |position|
        next if target_mask && !target_mask[position + 1]

        correct_targets += 1 if correct_prediction?(logits[position], tokens[position + 1])
        target_count += 1
      end
      [correct_targets, target_count]
    end

    def correct_prediction?(row, target)
      row.is_a?(Array) && row.any? && row.each_with_index.max_by { |value, _index| value }[1] == target
    end
    private_class_method :correct_prediction?
  end

  class Evaluation
    def initialize(model:, loss_function:)
      raise ArgumentError, 'model must respond to forward' unless model.respond_to?(:forward)
      raise ArgumentError, 'loss_function must respond to forward' unless loss_function.respond_to?(:forward)

      @model = model
      @loss_function = loss_function
    end

    def evaluate(token_sequences)
      validate_sequences!(token_sequences)
      results = token_sequences.map { |sample| evaluate_sample(sample) }
      aggregate_results(results, assistant_only?(token_sequences))
    end

    private

    def validate_sequences!(sequences)
      valid = sequences.is_a?(Array) && !sequences.empty? && sequences.all? { |sample| valid_sample?(sample) }
      raise ArgumentError, 'token_sequences must be a non-empty array of sequences (length >= 2)' unless valid
    end

    def valid_sample?(sample)
      tokens, mask = sample_parts(sample)
      tokens.is_a?(Array) && tokens.length >= 2 && valid_target_mask?(mask, tokens.length)
    end

    def sample_parts(sample)
      sample.is_a?(Hash) ? [sample[:tokens], sample[:target_mask]] : [sample, nil]
    end

    def valid_target_mask?(mask, token_count)
      return true unless mask

      mask.is_a?(Array) && mask.length == token_count && mask.all? { |value| [true, false].include?(value) }
    end

    def evaluate_sample(sample)
      tokens, target_mask = sample_parts(sample)
      logits = @model.forward(tokens)
      loss_result = sample_loss(logits, tokens, target_mask)
      correct_targets, target_count = EvaluationAccuracy.counts(logits, tokens, target_mask)
      loss_result.merge(correct_targets: correct_targets, target_count: target_count)
    end

    def sample_loss(logits, tokens, target_mask)
      if @loss_function.respond_to?(:loss_sum_and_count)
        details = counted_loss(logits, tokens, target_mask)
        return {
          loss: details.fetch(:loss_sum).to_f / details.fetch(:target_count),
          loss_sum: details.fetch(:loss_sum),
          loss_target_count: details.fetch(:target_count)
        }
      end

      { loss: ordinary_loss(logits, tokens, target_mask), loss_sum: nil, loss_target_count: 0 }
    end

    def counted_loss(logits, tokens, target_mask)
      if target_mask
        @loss_function.loss_sum_and_count(logits, tokens, target_mask: target_mask)
      else
        @loss_function.loss_sum_and_count(logits, tokens)
      end
    end

    def ordinary_loss(logits, tokens, target_mask)
      if target_mask
        @loss_function.forward(logits, tokens, target_mask: target_mask)
      else
        @loss_function.forward(logits, tokens)
      end
    end

    def assistant_only?(sequences)
      sequences.all? { |sample| sample.is_a?(Hash) && sample[:target_mask].is_a?(Array) }
    end

    def aggregate_results(results, assistant_only)
      totals = aggregate_totals(results)
      mean_example_loss = results.sum { |result| result[:loss] } / results.length.to_f
      mean_loss = if totals[:loss_target_count].positive?
                    totals[:loss_sum] / totals[:loss_target_count]
                  else
                    mean_example_loss
                  end
      result_metrics(mean_loss, mean_example_loss, totals, assistant_only, results.length)
    end

    def aggregate_totals(results)
      {
        loss_sum: results.sum { |result| result[:loss_sum] || 0.0 },
        loss_target_count: results.sum { |result| result[:loss_target_count] },
        target_count: results.sum { |result| result[:target_count] },
        correct_targets: results.sum { |result| result[:correct_targets] }
      }
    end

    def result_metrics(mean_loss, mean_example_loss, totals, assistant_only, examples)
      {
        loss: mean_loss,
        perplexity: Math.exp([mean_loss, 700.0].min),
        examples: examples,
        mean_example_loss: mean_example_loss,
        token_weighted_loss: totals[:loss_target_count].positive? ? mean_loss : nil,
        target_tokens: totals[:target_count],
        token_accuracy: token_accuracy(totals),
        metric_scope: assistant_only ? 'assistant_only' : 'all_token'
      }
    end

    def token_accuracy(totals)
      return unless totals[:target_count].positive?

      totals[:correct_targets].to_f / totals[:target_count]
    end
  end
end
