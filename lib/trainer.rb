module NanoLLM
  class Trainer
    attr_reader :history, :timings

    def initialize(model:, loss_function:, optimizer: nil, epochs: 1, batch_size: 1, seed: 42, gradient_clip_norm: nil, scheduler: nil)
      raise ArgumentError, "epochs must be a positive integer" unless epochs.is_a?(Integer) && epochs.positive?
      raise ArgumentError, "batch_size must be a positive integer" unless batch_size.is_a?(Integer) && batch_size.positive?
      raise ArgumentError, "seed must be an integer" unless seed.is_a?(Integer)
      if gradient_clip_norm && !(gradient_clip_norm.is_a?(Numeric) && gradient_clip_norm.positive? && gradient_clip_norm.finite?)
        raise ArgumentError, "gradient_clip_norm must be a positive finite number or nil"
      end
      raise ArgumentError, "model must respond to forward" unless model.respond_to?(:forward)
      raise ArgumentError, "loss_function must respond to forward" unless loss_function.respond_to?(:forward)
      if optimizer
        raise ArgumentError, "model must respond to backward and parameters for training" unless %i[backward parameters].all? { |m| model.respond_to?(m) }
        raise ArgumentError, "loss_function must respond to backward for training" unless loss_function.respond_to?(:backward)
        raise ArgumentError, "optimizer must respond to step" unless optimizer.respond_to?(:step)
      end
      @model, @loss_function, @optimizer, @epochs = model, loss_function, optimizer, epochs
      @batch_size, @seed = batch_size, seed
      @gradient_clip_norm = gradient_clip_norm&.to_f
      @scheduler = scheduler
      @history = []
      @timings = {}
    end

    # Performs mini-batch optimization and records gradient diagnostics once per epoch.
    # Validation sequences are evaluated without backward passes or parameter updates.
    def fit(token_sequences, validation_sequences: nil, on_epoch: nil, &block)
      on_epoch ||= block
      validate_sequences!(token_sequences)
      validate_sequences!(validation_sequences) if validation_sequences
      @history = []
      @timings = {
        model_forward_seconds: 0.0,
        backward_pass_seconds: 0.0,
        optimizer_step_seconds: 0.0,
        gradient_accumulation_seconds: 0.0
      }
      training_started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      random = Random.new(@seed)
      @epochs.times do |epoch|
        @optimizer.learning_rate = @scheduler.rate_for(epoch + 1) if @scheduler && @optimizer.respond_to?(:learning_rate=)
        losses = []
        gradient_norms = []
        clipped_gradients = 0
        shuffled = token_sequences.shuffle(random: random)
        batches = shuffled.each_slice(@batch_size)
        batches.each do |batch|
          batch_gradients = nil
          batch.each do |sample|
            tokens, target_mask = unpack_sample(sample)
            stage_started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
            logits = @model.forward(tokens)
            losses << forward_loss(logits, tokens, target_mask)
            @timings[:model_forward_seconds] += elapsed_since(stage_started)
            next unless @optimizer

            stage_started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
            gradients = @model.backward(backward_loss(logits, tokens, target_mask))
            @timings[:backward_pass_seconds] += elapsed_since(stage_started)
            stage_started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
            batch_gradients = accumulate_gradients(batch_gradients, gradients)
            @timings[:gradient_accumulation_seconds] += elapsed_since(stage_started)
          end
          next unless @optimizer

          stage_started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
          gradients = scale_gradients(batch_gradients, 1.0 / batch.length)
          norm = gradient_norm(gradients)
          raise FloatDomainError, "gradient norm must be finite" unless norm.finite?
          gradient_norms << norm
          if @gradient_clip_norm && norm > @gradient_clip_norm
            gradients = scale_gradients(gradients, @gradient_clip_norm / norm)
            clipped_gradients += 1
          end
          @timings[:gradient_accumulation_seconds] += elapsed_since(stage_started)
          stage_started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
          @optimizer.step(@model.parameters, gradients)
          @timings[:optimizer_step_seconds] += elapsed_since(stage_started)
        end


        metrics = {
          epoch: epoch + 1,
          loss: losses.sum / losses.length.to_f,
          gradient_norm: gradient_norms.empty? ? nil : gradient_norms.sum / gradient_norms.length.to_f,
          max_gradient_norm: gradient_norms.max,
          clipped_gradients: clipped_gradients,
          batch_size: @batch_size,
          optimizer_steps: gradient_norms.length,
          learning_rate_history: @optimizer&.respond_to?(:learning_rate) ? @optimizer.learning_rate : nil,
          gradient_clip_norm: @gradient_clip_norm,
          learning_rate: @optimizer&.respond_to?(:learning_rate) ? @optimizer.learning_rate : nil
        }
        metrics[:validation_loss] = evaluate_loss(validation_sequences) if validation_sequences
        @history << metrics
        on_epoch.call(metrics) if on_epoch
      end
      @timings[:training_seconds] = elapsed_since(training_started)
      @history
    end

    private

    def elapsed_since(started_at)
      Process.clock_gettime(Process::CLOCK_MONOTONIC) - started_at
    end

    def accumulate_gradients(current, incoming)
      return Marshal.load(Marshal.dump(incoming)) unless current
      case current
      when Array
        current.zip(incoming).map { |left, right| accumulate_gradients(left, right) }
      when Hash
        current.each_with_object({}) { |(key, value), result| result[key] = accumulate_gradients(value, incoming.fetch(key)) }
      when Numeric
        current + incoming
      else
        raise ArgumentError, "gradient tree must contain only arrays, hashes, and numeric leaves"
      end
    end


    def gradient_norm(value)
      sum_squares = 0.0
      visit = lambda do |node|
        case node
        when Array
          node.each { |child| visit.call(child) }
        when Hash
          node.each_value { |child| visit.call(child) }
        when Numeric
          raise FloatDomainError, "gradient values must be finite" unless node.finite?
          sum_squares += node.to_f * node.to_f
        else
          raise ArgumentError, "gradient tree must contain only arrays, hashes, and numeric leaves"
        end
      end
      visit.call(value)
      Math.sqrt(sum_squares)
    end

    def scale_gradients(value, scale)
      case value
      when Array
        value.map { |child| scale_gradients(child, scale) }
      when Hash
        value.transform_values { |child| scale_gradients(child, scale) }
      when Numeric
        value * scale
      else
        raise ArgumentError, "gradient tree must contain only arrays, hashes, and numeric leaves"
      end
    end

    def evaluate_loss(sequences)
      losses = sequences.map do |sample|
        tokens, target_mask = unpack_sample(sample)
        forward_loss(@model.forward(tokens), tokens, target_mask)
      end
      losses.sum / losses.length.to_f
    end

    def forward_loss(logits, tokens, target_mask)
      target_mask ? @loss_function.forward(logits, tokens, target_mask: target_mask) : @loss_function.forward(logits, tokens)
    end


    def backward_loss(logits, tokens, target_mask)
      target_mask ? @loss_function.backward(logits, tokens, target_mask: target_mask) : @loss_function.backward(logits, tokens)
    end


    def unpack_sample(sample)
      if sample.is_a?(Hash)
        [sample.fetch(:tokens), sample[:target_mask]]
      else
        [sample, nil]
      end
    end

    def validate_sequences!(sequences)
      unless sequences.is_a?(Array) && !sequences.empty? && sequences.all? do |sample|
        tokens, mask = unpack_sample(sample)
        tokens.is_a?(Array) && tokens.length >= 2 && tokens.all? { |id| id.is_a?(Integer) } &&
          (mask.nil? || (mask.is_a?(Array) && mask.length == tokens.length && mask.all? { |value| value == true || value == false }))
      end
        raise ArgumentError, "token_sequences must be a non-empty array of integer token sequences (length >= 2)"
      end
    end
  end
end
