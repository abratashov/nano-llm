module NanoLLM
  class Evaluation
    def initialize(model:, loss_function:)
      raise ArgumentError, "model must respond to forward" unless model.respond_to?(:forward)
      raise ArgumentError, "loss_function must respond to forward" unless loss_function.respond_to?(:forward)
      @model, @loss_function = model, loss_function
    end

    def evaluate(token_sequences)
      unless token_sequences.is_a?(Array) && !token_sequences.empty? && token_sequences.all? do |sample|
        s = sample.is_a?(Hash) ? sample[:tokens] : sample
        mask = sample.is_a?(Hash) ? sample[:target_mask] : nil
        s.is_a?(Array) && s.length >= 2 &&
          (mask.nil? || (mask.is_a?(Array) && mask.length == s.length && mask.all? { |value| value == true || value == false }))
      end
        raise ArgumentError, "token_sequences must be a non-empty array of sequences (length >= 2)"
      end

      per_example_losses = []
      total_loss = 0.0
      total_targets = 0
      loss_target_count = 0
      correct_targets = 0
      assistant_only = token_sequences.all? { |sample| sample.is_a?(Hash) && sample[:target_mask].is_a?(Array) }

      token_sequences.each do |sample|
        tokens = sample.is_a?(Hash) ? sample.fetch(:tokens) : sample
        target_mask = sample.is_a?(Hash) ? sample[:target_mask] : nil
        logits = @model.forward(tokens)
        (0...tokens.length - 1).each do |position|
          next if target_mask && !target_mask[position + 1]
          row = logits[position]
          target = tokens[position + 1]
          correct_targets += 1 if row.is_a?(Array) && row.any? && row.each_with_index.max_by { |value, _index| value }[1] == target
          total_targets += 1
        end
        if @loss_function.respond_to?(:loss_sum_and_count)
          details = target_mask ?
            @loss_function.loss_sum_and_count(logits, tokens, target_mask: target_mask) :
            @loss_function.loss_sum_and_count(logits, tokens)
          total_loss += details.fetch(:loss_sum)
          loss_target_count += details.fetch(:target_count)
          per_example_losses << details.fetch(:loss_sum).to_f / details.fetch(:target_count)
        else
          per_example_losses << (target_mask ?
            @loss_function.forward(logits, tokens, target_mask: target_mask) :
            @loss_function.forward(logits, tokens))
        end
      end

      mean_example_loss = per_example_losses.sum / per_example_losses.length.to_f
      token_weighted = loss_target_count.positive?
      mean_loss = token_weighted ? total_loss / loss_target_count : mean_example_loss
      {
        loss: mean_loss,
        perplexity: Math.exp([mean_loss, 700.0].min),
        examples: per_example_losses.length,
        mean_example_loss: mean_example_loss,
        token_weighted_loss: token_weighted ? mean_loss : nil,
        target_tokens: total_targets,
        token_accuracy: total_targets.positive? ? correct_targets.to_f / total_targets : nil,
        metric_scope: assistant_only ? "assistant_only" : "all_token"
      }
    end
  end
end
