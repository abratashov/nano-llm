# frozen_string_literal: true

require 'json'
require 'yaml'
require_relative 'checkpoint'
require_relative '../data/tokenizer'
require_relative '../nn/model_factory'
require_relative 'text_generator'
require_relative 'chat_session'
require_relative '../data/dataset'
require_relative '../data/answer_retriever'
module NanoLLM
  module ModelRuntimeLoading
    private

    def validate_model_name!(model_name)
      valid = model_name.is_a?(String) &&
              ModelRuntime::MODEL_NAME_PATTERN.match?(model_name) &&
              !%w[. ..].include?(model_name)
      return if valid

      raise ArgumentError, 'invalid model name; use letters, digits, dots, underscores, or hyphens'
    end

    def load_model_assets
      paths = model_asset_paths
      validate_model_assets!(paths)
      @config = JSON.parse(File.read(paths[:config]), symbolize_names: true)
      @tokenizer = Tokenizer.load(paths[:tokenizer])
      @model = ModelFactory.build(tokenizer: @tokenizer, config: @config)
      Checkpoint.load(paths[:checkpoint], model: @model)
    end

    def model_asset_paths
      filenames = { config: 'config.json', tokenizer: 'tokenizer.json', checkpoint: 'checkpoint.json' }
      filenames.to_h { |name, filename| [name, File.join(@model_dir, filename)] }
    end

    def validate_model_assets!(paths)
      return if paths.values.all? { |path| File.file?(path) }

      raise ArgumentError, "model '#{@model_name}' is not built; run bin/build #{@model_name} first"
    end

    def load_chat_config
      config_path = File.join(@model_dir, 'config.yml')
      return @config.fetch(:chat, {}) unless File.file?(config_path)

      source_config = YAML.safe_load_file(config_path, permitted_classes: [], permitted_symbols: [], aliases: false)
      raise ArgumentError, 'model source config must be a Hash' unless source_config.is_a?(Hash)

      source_chat = source_config.fetch('chat', {})
      raise ArgumentError, 'chat config must be a Hash' unless source_chat.is_a?(Hash)

      @config.fetch(:chat, {}).merge(ModelFactory.symbolize_keys(source_chat))
    end
  end

  module ModelRuntimeChat
    private

    def chat_settings(options)
      defaults = {
        retrieval: nil,
        max_new_tokens: ChatSession::DEFAULT_MAX_NEW_TOKENS,
        response_size: nil,
        reset_each_message: false
      }
      unknown = options.keys - defaults.keys
      raise ArgumentError, "unknown chat options: #{unknown.join(', ')}" unless unknown.empty?

      defaults.merge(options)
    end

    def validate_retrieval_setting!(retrieval)
      return if retrieval.nil? || [true, false].include?(retrieval)

      raise ArgumentError, 'retrieval must be true, false, or nil'
    end

    def build_chat_session(generator, chat_config, settings)
      retriever = build_retriever(chat_config, settings[:retrieval])
      ChatSession.new(tokenizer: @tokenizer, generator: generator, **session_settings(chat_config, settings, retriever))
    end

    def session_settings(chat_config, settings, retriever)
      {
        max_new_tokens: settings[:max_new_tokens],
        response_size: settings[:response_size],
        reset_each_message: settings[:reset_each_message],
        context_length: @config.fetch(:architecture).fetch(:context_length),
        system_prompt: chat_config[:system_prompt],
        retriever: retriever,
        fallback_response: chat_config[:fallback_response]
      }
    end

    def build_retriever(chat_config, retrieval)
      retrieval_config = chat_config.fetch(:retrieval, {})
      enabled = retrieval.nil? ? retrieval_config.fetch(:enabled, false) : retrieval
      return unless enabled

      train_path = File.join(@model_dir, 'data', 'train.yml')
      raise ArgumentError, "chat retrieval is enabled but the training dataset is missing: #{train_path}" unless
        File.file?(train_path)

      AnswerRetriever.new(
        dataset: Dataset.load(train_path),
        minimum_similarity: retrieval_config.fetch(:minimum_similarity, 0.8)
      )
    end

    def ready_message
      "Chat ready for model '#{@model_name}'. Commands: /help, /h, /history, /reset, /r, /exit, /q, \\q"
    end

    def chat_loop(session, input, output)
      loop do
        output.print 'You> '
        message = input.gets
        break unless message
        break if exit_command?(message)

        process_chat_message(session, message, output)
      end
    end

    def exit_command?(line)
      %w[/exit /quit \q /q exit quit].include?(line.strip.downcase)
    end

    def process_chat_message(session, line, output)
      message = line.strip
      return if message.empty?
      return if process_command?(session, message, output)

      output.puts "Assistant> #{session.reply(message)}"
    end

    def process_command?(session, message, output)
      return false unless %w[/reset /help /history].include?(message.downcase)

      handle_command(session, message.downcase, output)
      true
    end

    def handle_command(session, command, output)
      case command
      when '/reset' then reset_session(session, output)
      when '/help' then print_help(output)
      when '/history' then print_history(session, output)
      end
    end

    def reset_session(session, output)
      session.reset
      output.puts 'History cleared.'
    end

    def print_help(output)
      output.puts 'Commands: /help, /history, /reset, /exit'
    end

    def print_history(session, output)
      session.history.each { |entry| output.puts "#{entry[:role]}> #{entry[:content]}" }
    end
  end

  class ModelRuntime
    MODEL_NAME_PATTERN = /\A[a-zA-Z0-9][a-zA-Z0-9._-]*\z/
    include ModelRuntimeLoading
    include ModelRuntimeChat

    attr_reader :model_name, :model_dir, :tokenizer, :model, :config

    def initialize(model_name, root: File.expand_path('../..', __dir__))
      validate_model_name!(model_name)
      @model_name = model_name
      @model_dir = File.join(root, 'artefacts', model_name)
      load_model_assets
    end

    def chat(input: $stdin, output: $stdout, **options)
      settings = chat_settings(options)
      validate_retrieval_setting!(settings[:retrieval])
      generator = build_generator
      chat_config = load_chat_config
      session = build_chat_session(generator, chat_config, settings)
      output.puts ready_message
      chat_loop(session, input, output)
      output.puts 'Bye.'
    end

    private

    def build_generator
      TextGenerator.new(
        model: @model,
        context_length: @config.fetch(:architecture).fetch(:context_length),
        seed: @config.fetch(:training).fetch(:seed)
      )
    end
  end
end
