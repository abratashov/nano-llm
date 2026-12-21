# frozen_string_literal: true

require 'matrix'

module NeuralNet
  module MatrixOperations
    module_function

    def add_bias(matrix, bias)
      ::Matrix.build(matrix.row_count, matrix.column_count) do |row, column|
        matrix[row, column] + bias[0, column]
      end
    end

    def hadamard(left, right)
      ::Matrix.build(left.row_count, left.column_count) do |row, column|
        left[row, column] * right[row, column]
      end
    end

    def map(matrix, &operation)
      ::Matrix.build(matrix.row_count, matrix.column_count) do |row, column|
        operation.call(matrix[row, column])
      end
    end

    def average_columns(matrix)
      ::Matrix[matrix.column_vectors.map { |column| column.inject(0.0, :+) / matrix.row_count }]
    end

    def softmax(matrix)
      rows = matrix.to_a.map do |row|
        exponentials = row.map { |value| Math.exp(value - row.max) }
        total = exponentials.sum
        exponentials.map { |value| value / total }
      end
      ::Matrix[*rows]
    end

    def softmax_backward(gradient, output)
      rows = output.row_count.times.map do |row|
        dot = output.row(row).each_with_index.sum do |value, column|
          value * gradient[row, column]
        end
        output.row(row).each_with_index.map do |value, column|
          value * (gradient[row, column] - dot)
        end
      end
      ::Matrix[*rows]
    end
  end

  module Activations
    AVAILABLE = %i[sigmoid tanh relu identity softmax].freeze

    class << self
      def apply(matrix, name)
        return MatrixOperations.softmax(matrix) if name == :softmax

        MatrixOperations.map(matrix) do |value|
          case name
          when :sigmoid then sigmoid(value)
          when :tanh then Math.tanh(value)
          when :relu then [value, 0].max
          when :identity then value
          end
        end
      end

      def backward(gradient, pre_activation, output, name)
        return MatrixOperations.softmax_backward(gradient, output) if name == :softmax

        derivative_input = %i[sigmoid tanh].include?(name) ? output : pre_activation
        derivative = MatrixOperations.map(derivative_input) { |value| derivative(value, name) }
        MatrixOperations.hadamard(gradient, derivative)
      end

      private

      def sigmoid(value)
        if value.negative?
          exponential = Math.exp(value)
          exponential / (1.0 + exponential)
        else
          1.0 / (1.0 + Math.exp(-value))
        end
      end

      def derivative(value, name)
        case name
        when :sigmoid then value * (1 - value)
        when :tanh then 1 - (value**2)
        when :relu then value.positive? ? 1.0 : 0.0
        when :identity then 1.0
        end
      end
    end
  end

  module LossFunctions
    AVAILABLE = %i[binary_cross_entropy categorical_cross_entropy mean_squared_error].freeze
    EPSILON = 1e-8

    module_function

    def calculate(predictions, targets, name)
      total = targets.to_a.zip(predictions.to_a).sum do |target_row, prediction_row|
        target_row.zip(prediction_row).sum do |target, prediction|
          value_loss(target, prediction, name)
        end
      end
      divisor = predictions.row_count
      divisor *= predictions.column_count if name == :mean_squared_error
      total / divisor
    end

    def output_gradient(predictions, targets, name)
      return predictions - targets unless name == :mean_squared_error

      (predictions - targets) * (1.0 / predictions.column_count)
    end

    def value_loss(target, prediction, name)
      case name
      when :binary_cross_entropy then binary_loss(target, prediction)
      when :categorical_cross_entropy then -target * Math.log(prediction + EPSILON)
      when :mean_squared_error then ((prediction - target)**2) / 2.0
      end
    end
    private_class_method :value_loss

    def binary_loss(target, prediction)
      positive_term = target * Math.log(prediction + EPSILON)
      negative_term = (1 - target) * Math.log(1 - prediction + EPSILON)
      -(positive_term + negative_term)
    end
    private_class_method :binary_loss
  end

  module NetworkConfiguration
    module_function

    def validate_layer_sizes!(sizes)
      valid = sizes.is_a?(Array) && sizes.length >= 2 &&
              sizes.all? { |size| size.is_a?(Integer) && size.positive? }
      raise ArgumentError, 'layer_sizes must contain at least two positive integers' unless valid
    end

    def activations(names, layer_count)
      validate_activation_input!(names)
      normalized = names ? names.map(&:to_sym) : default_activations(layer_count)
      valid = normalized.length == layer_count - 1 &&
              normalized.all? { |name| Activations::AVAILABLE.include?(name) }
      return normalized if valid

      raise ArgumentError, "activations must contain one supported activation per layer: #{Activations::AVAILABLE}"
    end

    def validate_activation_input!(names)
      valid = names.nil? ||
              (names.is_a?(Array) && names.all? { |name| name.is_a?(String) || name.is_a?(Symbol) })
      raise ArgumentError, 'activations must be an array of activation names' unless valid
    end

    def default_activations(layer_count)
      Array.new(layer_count - 2, :tanh) + [:sigmoid]
    end

    def loss(name, output_activation)
      normalized = name.to_sym if name.is_a?(String) || name.is_a?(Symbol)
      raise ArgumentError, "loss must be one of #{LossFunctions::AVAILABLE}" unless
        LossFunctions::AVAILABLE.include?(normalized)

      expected = { binary_cross_entropy: :sigmoid, categorical_cross_entropy: :softmax }
      required = expected[normalized]
      return normalized if required.nil? || output_activation == required

      raise ArgumentError, "#{normalized} requires a #{required} output activation"
    end

    def matrix(values)
      matrix = values.is_a?(::Matrix) ? values : build_matrix(values)
      valid = matrix.row_count.positive? && matrix.column_count.positive? &&
              matrix.to_a.flatten.all? { |value| value.is_a?(Numeric) && value.finite? }
      raise ArgumentError, 'expected a non-empty matrix of finite numbers' unless valid

      matrix
    end

    def build_matrix(values)
      raise ArgumentError, 'expected a non-empty rectangular matrix of finite numbers' unless valid_matrix_rows?(values)

      ::Matrix[*values]
    end

    def valid_matrix_rows?(values)
      return false unless values.is_a?(Array) && !values.empty?
      return false unless rectangular_rows?(values)
      return false unless values.first.any?

      values.flatten.all? { |value| value.is_a?(Numeric) && value.finite? }
    end

    def rectangular_rows?(values)
      values.all? { |row| row.is_a?(Array) && row.length == values.first.length }
    end

    def validate_inputs!(inputs, input_size)
      return if inputs.column_count == input_size

      raise ArgumentError, "inputs must have #{input_size} columns"
    end

    def validate_training_data!(inputs, targets, layer_sizes, loss)
      validate_inputs!(inputs, layer_sizes.first)
      validate_targets_shape!(inputs, targets, layer_sizes.last)
      validate_target_values!(targets, loss)
    end

    def validate_targets_shape!(inputs, targets, output_size)
      valid = targets.row_count == inputs.row_count && targets.column_count == output_size
      return if valid

      raise ArgumentError, "targets must have shape [#{inputs.row_count}, #{output_size}]"
    end

    def validate_target_values!(targets, loss)
      values_are_valid = targets.to_a.flatten.all? do |value|
        value.is_a?(Numeric) && value.finite? &&
          (loss == :mean_squared_error || value.between?(0, 1))
      end
      raise ArgumentError, 'targets must be finite; cross-entropy targets must be in [0, 1]' unless values_are_valid

      validate_categorical_targets!(targets) if loss == :categorical_cross_entropy
    end

    def validate_categorical_targets!(targets)
      normalized = targets.to_a.all? { |row| (row.sum - 1.0).abs <= 1e-8 }
      return if normalized

      raise ArgumentError, 'categorical_cross_entropy targets must sum to 1 for each row'
    end

    def validate_training_options!(options)
      validate_training_counts!(options.epochs, options.progress_interval)
      validate_debug_options!(options.debug, options.show_epochs_amount)
      validate_learning_rate!(options.learning_rate)
    end

    def validate_training_counts!(epochs, progress_interval)
      return if positive_integer?(epochs) && positive_integer?(progress_interval)

      raise ArgumentError, 'epochs and progress_interval must be positive integers'
    end

    def validate_debug_options!(debug, show_epochs_amount)
      raise ArgumentError, 'debug must be true or false' unless [true, false].include?(debug)
      return if show_epochs_amount.is_a?(Integer) && show_epochs_amount >= 0

      raise ArgumentError, 'show_epochs_amount must be a non-negative integer'
    end

    def validate_learning_rate!(rate)
      return if rate.is_a?(Numeric) && rate.finite? && rate.positive?

      raise ArgumentError, 'learning_rate must be a positive finite number'
    end

    def positive_integer?(value)
      value.is_a?(Integer) && value.positive?
    end
  end

  module Backpropagation
    Pass = Struct.new(
      :weights, :activations, :pre_activations, :targets, :activation_names, :loss,
      keyword_init: true
    )

    module_function

    def gradients(pass, deltas: nil)
      deltas ||= calculate_deltas(pass)
      pass.weights.each_index.map do |index|
        weight_gradient = (pass.activations[index].t * deltas[index]) *
                          (1.0 / pass.activations.first.row_count)
        [weight_gradient, MatrixOperations.average_columns(deltas[index])]
      end
    end

    def update(weights, biases, gradients, rate)
      updated_weights = weights.each_index.map do |index|
        weights[index] - (gradients[index][0] * rate)
      end
      updated_biases = biases.each_index.map do |index|
        biases[index] - (gradients[index][1] * rate)
      end
      [updated_weights, updated_biases]
    end

    def trace(pass)
      deltas = calculate_deltas(pass)
      {
        deltas: deltas,
        activation_gradients: activation_gradients(pass, deltas)
      }
    end

    def activation_gradients(pass, deltas)
      last_layer = pass.weights.length - 1
      gradients = hidden_activation_gradients(pass, deltas, last_layer)
      gradients[last_layer] = output_activation_gradient(pass)
      gradients
    end

    def hidden_activation_gradients(pass, deltas, last_layer)
      (0...last_layer).map { |index| deltas[index + 1] * pass.weights[index + 1].t }
    end

    def calculate_deltas(pass)
      deltas = Array.new(pass.weights.length)
      last_layer = pass.weights.length - 1
      deltas[last_layer] = output_delta(pass, last_layer)
      hidden_deltas(pass, deltas, last_layer)
    end

    def output_delta(pass, last_layer)
      gradient = LossFunctions.output_gradient(pass.activations.last, pass.targets, pass.loss)
      return gradient if simplified_output_gradient?(pass.loss)

      activation_backward(
        gradient,
        pass.pre_activations[last_layer],
        pass.activations.last,
        pass.activation_names.last
      )
    end

    def hidden_deltas(pass, deltas, last_layer)
      (last_layer - 1).downto(0) do |index|
        deltas[index] = hidden_delta(pass, deltas, index)
      end
      deltas
    end

    def output_activation_gradient(pass)
      predictions = pass.activations.last
      targets = pass.targets
      ::Matrix.build(predictions.row_count, predictions.column_count) do |row, column|
        activation_gradient_value(
          predictions[row, column], targets[row, column], pass.loss, predictions.column_count
        )
      end
    end

    def activation_gradient_value(prediction, target, loss, output_size)
      case loss
      when :binary_cross_entropy then binary_cross_entropy_gradient(prediction, target)
      when :categorical_cross_entropy then -target / (prediction + LossFunctions::EPSILON)
      when :mean_squared_error then (prediction - target) / output_size
      end
    end

    def binary_cross_entropy_gradient(prediction, target)
      -(target / (prediction + LossFunctions::EPSILON)) +
        ((1 - target) / (1 - prediction + LossFunctions::EPSILON))
    end

    def hidden_delta(pass, deltas, index)
      upstream = deltas[index + 1] * pass.weights[index + 1].t
      activation_backward(
        upstream, pass.pre_activations[index], pass.activations[index + 1], pass.activation_names[index]
      )
    end

    def activation_backward(gradient, pre_activation, output, name)
      Activations.backward(gradient, pre_activation, output, name)
    end
    private_class_method :activation_backward

    def simplified_output_gradient?(loss)
      %i[binary_cross_entropy categorical_cross_entropy].include?(loss)
    end
    private_class_method :simplified_output_gradient?
  end

  module WeightInitialization
    module_function

    def matrices(layer_sizes, rng)
      layer_sizes.each_cons(2).map do |input_size, output_size|
        rows = Array.new(input_size) do
          Array.new(output_size) { gaussian(rng) }
        end
        ::Matrix[*rows]
      end
    end

    def gaussian(rng)
      first = 1.0 - rng.rand
      second = 1.0 - rng.rand
      Math.sqrt(-2.0 * Math.log(first)) * Math.cos(2.0 * Math::PI * second)
    end
    private_class_method :gaussian
  end

  module TrainingFormatting
    module_function

    def format_matrix(matrix)
      format_values(matrix.to_a)
    end

    def format_values(values)
      "[#{values.map do |value|
        value.is_a?(Array) ? format_values(value) : format_number(value)
      end.join(', ')}]"
    end

    def format_number(value)
      format('%.6f', value)
    end

    def activation_label(activations, index)
      return 'Output layer' if index == activations.length - 1
      return 'Hidden layer' if activations.length == 2

      "Hidden layer #{index + 1}"
    end
  end

  module TrainingOutput
    Epoch = Struct.new(
      :number, :total, :inputs, :targets, :layer_outputs, :pre_activations, :loss,
      :trace, :gradients, :old_weights, :old_biases, :weights, :biases, :activations, :rate,
      keyword_init: true
    )

    module_function

    def print_epoch(epoch)
      print_epoch_header(epoch)
      print_training_data(epoch)
      print_forward_propagation(epoch)
      print_loss(epoch)
      print_backpropagation(epoch)
      print_optimization(epoch)
      print_epoch_summary(epoch)
    end

    def print_epoch_header(epoch)
      puts "\n#{'═' * 52}"
      puts "EPOCH #{epoch.number} / #{epoch.total}"
      puts '═' * 52
    end

    def print_training_data(epoch)
      puts "\n1. TRAINING DATA"
      print_value('X', epoch.inputs)
      print_value('Y', epoch.targets)
    end

    def print_forward_propagation(epoch)
      puts "\n2. FORWARD PROPAGATION"
      puts '   Activation functions:'
      print_activation_names(epoch.activations)
      epoch.weights.each_index do |index|
        print_layer_forward(epoch, index)
      end
      print_value('Ŷ', epoch.layer_outputs.last)
    end

    def print_layer_forward(epoch, index)
      print_value("W[#{index + 1}]", epoch.old_weights[index])
      print_value("b[#{index + 1}]", epoch.old_biases[index])
      print_value("Z[#{index + 1}]", epoch.pre_activations[index])
      print_value("A[#{index + 1}]", epoch.layer_outputs[index + 1])
    end

    def print_loss(epoch)
      puts "\n3. LOSS"
      print_value('Y', epoch.targets, '       ')
      print_value('Ŷ', epoch.layer_outputs.last, '       ')
      print_value('Loss', epoch.loss, '    ')
    end

    def print_backpropagation(epoch)
      puts "\n4. BACKPROPAGATION"
      epoch.weights.each_index do |index|
        print_layer_gradients(epoch, index)
      end
    end

    def print_layer_gradients(epoch, index)
      layer = index + 1
      values = [
        ["dZ[#{layer}]", epoch.trace[:deltas][index]],
        ["dA[#{layer}]", epoch.trace[:activation_gradients][index]],
        ["dW[#{layer}]", epoch.gradients[index][0]],
        ["db[#{layer}]", epoch.gradients[index][1]]
      ]
      values.each { |label, value| print_value(label, value) }
    end

    def print_optimization(epoch)
      puts "\n5. OPTIMIZATION"
      puts "   α = #{TrainingFormatting.format_number(epoch.rate)}"
      epoch.weights.each_index do |index|
        print_layer_update(epoch, index)
      end
    end

    def print_layer_update(epoch, index)
      print_update("W[#{index + 1}]", epoch.old_weights[index], epoch.weights[index])
      print_update("b[#{index + 1}]", epoch.old_biases[index], epoch.biases[index])
    end

    def print_epoch_summary(epoch)
      puts "\n6. EPOCH SUMMARY"
      print_value('Loss', epoch.loss, '   ')
      puts '   Status = Training'
      puts "\n#{'═' * 52}\n"
    end

    def print_activation_names(activations)
      activations.each_with_index do |name, index|
        label = TrainingFormatting.activation_label(activations, index)
        puts "     #{label} = #{name}"
      end
    end

    def print_value(label, value, spacing = '')
      formatted = if value.is_a?(::Matrix)
                    TrainingFormatting.format_matrix(value)
                  else
                    TrainingFormatting.format_number(value)
                  end
      puts "   #{label}#{spacing} = #{formatted}"
    end

    def print_update(label, old_value, new_value)
      old_formatted = TrainingFormatting.format_matrix(old_value)
      new_formatted = TrainingFormatting.format_matrix(new_value)
      puts "   #{label} = #{old_formatted} → #{new_formatted}"
    end
  end

  module TrainedModelOutput
    Model = Struct.new(
      :layer_sizes, :activations, :epochs, :initial_loss, :final_loss, :weights, :biases,
      keyword_init: true
    )

    module_function

    def print(model)
      puts "\nFINAL TRAINED MODEL"
      print_summary(model)
      print_parameters(model.weights, model.biases)
      puts '   Status               = Trained'
    end

    def print_summary(model)
      puts "   Architecture         = #{model.layer_sizes.inspect}"
      puts '   Activation functions ='
      model.activations.each_with_index do |name, index|
        label = TrainingFormatting.activation_label(model.activations, index)
        puts "     #{label} = #{name}"
      end
      print_training_summary(model)
    end

    def print_training_summary(model)
      puts "   Total Epochs         = #{model.epochs}"
      puts "   Initial Loss         = #{TrainingFormatting.format_number(model.initial_loss)}"
      puts "   Final Loss           = #{TrainingFormatting.format_number(model.final_loss)}"
    end

    def print_parameters(weights, biases)
      weights.each_with_index do |weight, index|
        print_parameter("W[#{index + 1}]", weight)
        print_parameter("b[#{index + 1}]", biases[index])
      end
    end

    def print_parameter(label, matrix)
      value = TrainingFormatting.format_matrix(matrix)
      puts "   #{label}                  = #{value}"
    end
  end

  TrainingOptions = Struct.new(
    :epochs, :learning_rate, :progress_interval, :debug, :show_epochs_amount,
    keyword_init: true
  )

  module NetworkTraining
    private

    def run_training_epochs(inputs, targets, options)
      options.epochs.times do |epoch|
        epoch_loss = train_epoch(inputs, targets, options, epoch)
        report_progress(epoch, epoch_loss, options.progress_interval, options.epochs)
      end
    end

    def train_epoch(inputs, targets, options, epoch)
      state = build_training_state(inputs, targets, options, epoch)
      apply_gradients(state.gradients, options.learning_rate)
      print_updated_epoch(state) if state.trace
      state.loss
    end

    def build_training_state(inputs, targets, options, epoch)
      layer_outputs, pre_activations = forward_pass(inputs)
      state = TrainingOutput::Epoch.new(
        number: epoch + 1, total: options.epochs, inputs: inputs, targets: targets,
        layer_outputs: layer_outputs, pre_activations: pre_activations,
        loss: LossFunctions.calculate(layer_outputs.last, targets, loss),
        old_weights: weights, old_biases: biases, activations: activations,
        rate: options.learning_rate
      )
      calculate_training_gradients(state, targets, options, epoch)
      state
    end

    def calculate_training_gradients(state, targets, options, epoch)
      pass = backpropagation_pass(state.layer_outputs, state.pre_activations, targets)
      state.trace = Backpropagation.trace(pass) if detailed_epoch?(options, epoch)
      state.gradients = Backpropagation.gradients(pass, deltas: state.trace&.fetch(:deltas))
    end

    def print_updated_epoch(state)
      state.weights = weights
      state.biases = biases
      TrainingOutput.print_epoch(state)
    end

    def detailed_epoch?(options, epoch)
      options.debug && epoch < options.show_epochs_amount
    end

    def backpropagation_pass(layer_outputs, pre_activations, targets)
      Backpropagation::Pass.new(
        weights: weights,
        activations: layer_outputs,
        pre_activations: pre_activations,
        targets: targets,
        activation_names: activations,
        loss: loss
      )
    end

    def apply_gradients(gradients, rate)
      @weights, @biases = Backpropagation.update(weights, biases, gradients, rate)
    end

    def print_trained_model(options, initial_loss, final_loss)
      TrainedModelOutput.print(
        TrainedModelOutput::Model.new(
          layer_sizes: layer_sizes, activations: activations, epochs: options.epochs,
          initial_loss: initial_loss, final_loss: final_loss, weights: weights, biases: biases
        )
      )
    end

    def calculate_loss(inputs, targets)
      predictions = forward_pass(inputs).first.last
      LossFunctions.calculate(predictions, targets, loss)
    end

    def report_progress(epoch, epoch_loss, progress_interval, total_epochs)
      return unless (epoch % progress_interval).zero?

      puts format('Epoch %<epoch>d / %<total>d, Loss: %<loss>.6f',
                  epoch: epoch + 1, total: total_epochs, loss: epoch_loss)
    end
  end

  class Network
    include NetworkTraining

    attr_reader :layer_sizes, :activations, :loss, :weights, :biases

    def initialize(layer_sizes:, activations: nil, loss: :binary_cross_entropy, rng: Random.new)
      NetworkConfiguration.validate_layer_sizes!(layer_sizes)
      @layer_sizes = layer_sizes.dup.freeze
      @activations = NetworkConfiguration.activations(activations, layer_sizes.length).freeze
      @loss = NetworkConfiguration.loss(loss, @activations.last)
      @weights = WeightInitialization.matrices(layer_sizes, rng)
      @biases = layer_sizes.drop(1).map { |size| ::Matrix[Array.new(size, 0.0)] }
    end

    def forward(inputs)
      values = NetworkConfiguration.matrix(inputs)
      NetworkConfiguration.validate_inputs!(values, layer_sizes.first)
      forward_pass(values).first.last
    end

    def predict(inputs)
      forward(inputs)
    end

    # Keep debug controls as direct keywords to make the training API self-documenting.
    # rubocop:disable-next Metrics/ParameterLists
    def train(inputs, targets, epochs:, learning_rate:, progress_interval: 1000,
              debug: false, show_epochs_amount: 5)
      options = TrainingOptions.new(
        epochs: epochs, learning_rate: learning_rate, progress_interval: progress_interval,
        debug: debug, show_epochs_amount: show_epochs_amount
      )
      matrix_inputs, matrix_targets = validate_training_inputs(inputs, targets)
      NetworkConfiguration.validate_training_options!(options)
      initial_loss = calculate_loss(matrix_inputs, matrix_targets)
      run_training_epochs(matrix_inputs, matrix_targets, options)
      print_trained_model(options, initial_loss, calculate_loss(matrix_inputs, matrix_targets))
      self
    end

    private

    def validate_training_inputs(inputs, targets)
      matrices = [NetworkConfiguration.matrix(inputs), NetworkConfiguration.matrix(targets)]
      NetworkConfiguration.validate_training_data!(*matrices, layer_sizes, loss)
      matrices
    end

    def forward_pass(inputs)
      layer_outputs = [inputs]
      pre_activations = []
      weights.each_index do |index|
        pre_activation = MatrixOperations.add_bias(layer_outputs.last * weights[index], biases[index])
        pre_activations << pre_activation
        layer_outputs << Activations.apply(pre_activation, activations[index])
      end
      [layer_outputs, pre_activations]
    end
  end
end
