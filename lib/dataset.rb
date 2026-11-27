require "yaml"

module NanoLLM
  class Dataset
    ROLES = %w[user assistant].freeze

    attr_reader :records, :statistics

    def initialize(records)
      raise ArgumentError, "records must be an array" unless records.is_a?(Array)

      @records = records.map { |record| validate_record(record) }.freeze
      @statistics = calculate_statistics.freeze
    end

    def self.load(path)
      new(YAML.safe_load_file(path, permitted_classes: [], permitted_symbols: [], aliases: false))
    rescue Psych::Exception => error
      raise ArgumentError, "invalid dataset YAML: #{error.message}"
    end

    def texts
      records.flat_map { |record| record[:messages].map { |message| message[:content] } }
    end

    def conversations
      records.map { |record| record[:messages] }
    end

    private

    def validate_record(record)
      raise ArgumentError, "each record must be an object" unless record.is_a?(Hash)
      id = record["id"]
      messages = record["messages"]
      raise ArgumentError, "record id must be a non-empty string" unless id.is_a?(String) && !id.strip.empty?
      raise ArgumentError, "messages must be a non-empty array" unless messages.is_a?(Array) && !messages.empty?

      validated_messages = messages.each_with_index.map do |message, index|
        raise ArgumentError, "message #{index} must be an object" unless message.is_a?(Hash)
        role = message["role"]
        content = message["content"]
        raise ArgumentError, "message #{index} has invalid role" unless ROLES.include?(role)
        raise ArgumentError, "message #{index} content must be a non-empty string" unless content.is_a?(String) && !content.strip.empty?
        normalized = content.gsub(/[\r\n\t]+/, " ").gsub(/\s{2,}/, " ").strip
        raise ArgumentError, "message #{index} content is empty after normalization" if normalized.empty?
        { role: role, content: normalized }.freeze
      end

      unless validated_messages.first[:role] == "user" && validated_messages.last[:role] == "assistant"
        raise ArgumentError, "conversation must start with user and end with assistant"
      end
      validated_messages.each_cons(2) do |left, right|
        raise ArgumentError, "messages must alternate user and assistant" if left[:role] == right[:role]
      end
      { id: id, messages: validated_messages.freeze }.freeze
    end

    def calculate_statistics
      contents = texts
      lengths = contents.map { |text| text.split.size }
      { records: records.length, messages: contents.length, total_words: lengths.sum,
        min_words_per_message: lengths.min || 0, max_words_per_message: lengths.max || 0,
        average_words_per_message: lengths.empty? ? 0.0 : lengths.sum.to_f / lengths.size }.freeze
    end
  end
end
