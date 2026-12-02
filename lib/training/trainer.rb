# frozen_string_literal: true

module NanoLLM
  module TrainerValidation
    private

    def validate_initialization!(model, loss_function, optimizer, settings)
      validate_epochs!(settings[:epochs])
      validate_batch_size!(settings[:batch_size])
      validate_seed!(settings[:seed])
      validate_clip_norm!(settings[:gradient_clip_norm])
      validate_components!(model, loss_function, optimizer)
    end

    def validate_epochs!(epochs)
      return if epochs.is_a?(Integer) && epochs.positive?

      raise ArgumentError, 'epochs must be a positive integer'
    end

    def validate_batch_size!(batch_size)
      return if batch_size.is_a?(Integer) && batch_size.positive?

      raise ArgumentError, 'batch_size must be a positive integer'
    end

    def validate_seed!(seed)
      return if seed.is_a?(Integer)

      raise ArgumentError, 'seed must be an integer'
    end

    def validate_clip_norm!(value)
      return unless value
      return if value.is_a?(Numeric) && value.positive? && value.finite?

      raise ArgumentError, 'gradient_clip_norm must be a positive finite number or nil'
    end

    def validate_components!(model, loss_function, optimizer)
      raise ArgumentError, 'model must respond to forward' unless model.respond_to?(:forward)
      raise ArgumentError, 'loss_function must respond to forward' unless loss_function.respond_to?(:forward)
      return unless optimizer

      validate_training_components!(model, loss_function, optimizer)
    end

    def validate_training_components!(model, loss_function, optimizer)
      valid_model = %i[backward parameters].all? { |method| model.respond_to?(method) }
      raise ArgumentError, 'model must respond to backward and parameters for training' unless valid_model
      unless loss_function.respond_to?(:backward)
        raise ArgumentError,
              'loss_function must respond to backward for training'
      end
      raise ArgumentError, 'optimizer must respond to step' unless optimizer.respond_to?(:step)
    end

    def validate_sequences!(sequences)
      valid = sequences.is_a?(Array) && !sequences.empty? && sequences.all? { |sample| valid_sample?(sample) }
      return if valid

      raise ArgumentError, 'token_sequences must be a non-empty array of integer token sequences (length >= 2)'
    end

    def valid_sample?(sample)
      tokens, mask = unpack_sample(sample)
      valid_tokens?(tokens) && valid_target_mask?(mask, tokens.length)
    end

    def valid_tokens?(tokens)
      tokens.is_a?(Array) && tokens.length >= 2 && tokens.all?(Integer)
    end

    def valid_target_mask?(mask, token_count)
      mask.nil? || (mask.is_a?(Array) && mask.length == token_count && mask.all? do |value|
        [true, false].include?(value)
      end)
    end

    def unpack_sample(sample)
      sample.is_a?(Hash) ? [sample.fetch(:tokens), sample[:target_mask]] : [sample, nil]
    end
  end

  module TrainerGradientOperations
    private

    def accumulate_gradients(current, incoming)
      return Marshal.load(Marshal.dump(incoming)) unless current

      case current
      when Array then current.zip(incoming).map { |left, right| accumulate_gradients(left, right) }
      when Hash then current.each_with_object({}) do |(key, value), result|
        result[key] = accumulate_gradients(value, incoming.fetch(key))
      end
      when Numeric then current + incoming
      else raise ArgumentError, 'gradient tree must contain only arrays, hashes, and numeric leaves'
      end
    end

    def gradient_norm(value)
      total = 0.0
      visit_gradient_tree(value) { |number| total += number.to_f * number.to_f }
      Math.sqrt(total)
    end

    def visit_gradient_tree(value, &)
      case value
      when Array then value.each { |child| visit_gradient_tree(child, &) }
      when Hash then value.each_value { |child| visit_gradient_tree(child, &) }
      when Numeric then validate_gradient_number!(value, &)
      else raise ArgumentError, 'gradient tree must contain only arrays, hashes, and numeric leaves'
      end
    end

    def validate_gradient_number!(value)
      raise FloatDomainError, 'gradient values must be finite' unless value.finite?

      yield value
    end

    def scale_gradients(value, scale)
      case value
      when Array then value.map { |child| scale_gradients(child, scale) }
      when Hash then value.transform_values { |child| scale_gradients(child, scale) }
      when Numeric then value * scale
      else raise ArgumentError, 'gradient tree must contain only arrays, hashes, and numeric leaves'
      end
    end
  end

  module TrainerBatchExecution
    private

    def train_batch(batch, state)
      batch_gradients = batch.reduce(nil) { |current, sample| collect_sample(current, sample, state) }
      return unless @optimizer

      update_batch(batch_gradients, batch.length, state)
    end

    def collect_sample(current_gradients, sample, state)
      tokens, target_mask = unpack_sample(sample)
      started_at = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      logits = @model.forward(tokens)
      state[:losses] << forward_loss(logits, tokens, target_mask)
      @timings[:model_forward_seconds] += elapsed_since(started_at)
      return current_gradients unless @optimizer

      collect_sample_gradient(current_gradients, logits, tokens, target_mask)
    end

    def collect_sample_gradient(current_gradients, logits, tokens, target_mask)
      started_at = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      gradients = @model.backward(backward_loss(logits, tokens, target_mask))
      @timings[:backward_pass_seconds] += elapsed_since(started_at)
      accumulate_timed_gradients(current_gradients, gradients)
    end

    def accumulate_timed_gradients(current, incoming)
      started_at = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      result = accumulate_gradients(current, incoming)
      @timings[:gradient_accumulation_seconds] += elapsed_since(started_at)
      result
    end

    def update_batch(batch_gradients, batch_size, state)
      started_at = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      gradients = scale_gradients(batch_gradients, 1.0 / batch_size)
      norm = gradient_norm(gradients)
      raise FloatDomainError, 'gradient norm must be finite' unless norm.finite?

      state[:gradient_norms] << norm
      gradients = clip_gradients(gradients, norm, state)
      @timings[:gradient_accumulation_seconds] += elapsed_since(started_at)
      optimizer_step(gradients)
    end

    def clip_gradients(gradients, norm, state)
      return gradients unless @gradient_clip_norm && norm > @gradient_clip_norm

      state[:clipped_gradients] += 1
      scale_gradients(gradients, @gradient_clip_norm / norm)
    end

    def optimizer_step(gradients)
      started_at = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      @optimizer.step(@model.parameters, gradients)
      @timings[:optimizer_step_seconds] += elapsed_since(started_at)
    end
  end

  module TrainerEpochMetrics
    private

    def epoch_metrics(epoch, state)
      {
        epoch: epoch + 1,
        loss: state[:losses].sum / state[:losses].length.to_f,
        **gradient_metrics(state),
        batch_size: @batch_size,
        optimizer_steps: state[:gradient_norms].length,
        gradient_clip_norm: @gradient_clip_norm,
        **learning_rate_metrics
      }
    end

    def gradient_metrics(state)
      {
        gradient_norm: mean_gradient_norm(state[:gradient_norms]),
        max_gradient_norm: state[:gradient_norms].max,
        clipped_gradients: state[:clipped_gradients]
      }
    end

    def mean_gradient_norm(norms)
      norms.empty? ? nil : norms.sum / norms.length.to_f
    end

    def learning_rate_metrics
      rate = @optimizer.learning_rate if @optimizer.respond_to?(:learning_rate)
      { learning_rate_history: rate, learning_rate: rate }
    end
  end

  module TrainerLossOperations
    private

    def evaluate_loss(sequences)
      losses = sequences.map do |sample|
        tokens, target_mask = unpack_sample(sample)
        forward_loss(@model.forward(tokens), tokens, target_mask)
      end
      losses.sum / losses.length.to_f
    end

    def forward_loss(logits, tokens, target_mask)
      if target_mask
        @loss_function.forward(logits, tokens, target_mask: target_mask)
      else
        @loss_function.forward(logits, tokens)
      end
    end

    def backward_loss(logits, tokens, target_mask)
      if target_mask
        @loss_function.backward(logits, tokens, target_mask: target_mask)
      else
        @loss_function.backward(logits, tokens)
      end
    end
  end

  class Trainer
    DEFAULT_OPTIONS = {
      optimizer: nil,
      epochs: 1,
      batch_size: 1,
      seed: 42,
      gradient_clip_norm: nil,
      scheduler: nil
    }.freeze
    OPTION_KEYS = DEFAULT_OPTIONS.keys.freeze

    include TrainerValidation
    include TrainerGradientOperations
    include TrainerBatchExecution
    include TrainerEpochMetrics
    include TrainerLossOperations

    attr_reader :history, :timings

    def initialize(model:, loss_function:, **options)
      unknown = options.keys - OPTION_KEYS
      raise ArgumentError, "unknown trainer options: #{unknown.join(', ')}" unless unknown.empty?

      settings = DEFAULT_OPTIONS.merge(options)
      validate_initialization!(model, loss_function, settings[:optimizer], settings)
      assign_configuration(model, loss_function, settings)
    end

    def fit(token_sequences, validation_sequences: nil, on_epoch: nil, &block)
      on_epoch ||= block
      validate_sequences!(token_sequences)
      validate_sequences!(validation_sequences) if validation_sequences
      training_started = reset_fit_state
      random = Random.new(@seed)
      @epochs.times { |epoch| train_epoch(token_sequences, validation_sequences, epoch, random, on_epoch) }
      @timings[:training_seconds] = elapsed_since(training_started)
      @history
    end

    private

    def assign_configuration(model, loss_function, settings)
      @model = model
      @loss_function = loss_function
      @optimizer = settings[:optimizer]
      @epochs = settings[:epochs]
      @batch_size = settings[:batch_size]
      @seed = settings[:seed]
      @gradient_clip_norm = settings[:gradient_clip_norm]&.to_f
      @scheduler = settings[:scheduler]
      @history = []
      @timings = {}
    end

    def reset_fit_state
      @history = []
      @timings = initial_timings
      Process.clock_gettime(Process::CLOCK_MONOTONIC)
    end

    def initial_timings
      {
        model_forward_seconds: 0.0,
        backward_pass_seconds: 0.0,
        optimizer_step_seconds: 0.0,
        gradient_accumulation_seconds: 0.0
      }
    end

    def train_epoch(sequences, validation_sequences, epoch, random, on_epoch)
      update_learning_rate(epoch)
      state = { losses: [], gradient_norms: [], clipped_gradients: 0 }
      sequences.shuffle(random: random).each_slice(@batch_size) { |batch| train_batch(batch, state) }
      metrics = epoch_metrics(epoch, state)
      metrics[:validation_loss] = evaluate_loss(validation_sequences) if validation_sequences
      @history << metrics
      on_epoch&.call(metrics)
    end

    def update_learning_rate(epoch)
      return unless @scheduler && @optimizer.respond_to?(:learning_rate=)

      @optimizer.learning_rate = @scheduler.rate_for(epoch + 1)
    end

    def elapsed_since(started_at)
      Process.clock_gettime(Process::CLOCK_MONOTONIC) - started_at
    end
  end
end
