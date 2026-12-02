# frozen_string_literal: true

module NanoLLM
  class AnswerRetriever
    Retrieval = Struct.new(:question, :answer, :similarity, keyword_init: true)

    STOP_WORDS = %w[
      a an and are as at be by can could did do does for from how i in is it
      me of on or please the this that to was were what when where which who
      why would you
    ].to_set.freeze
    ANSWER_ONLY_BLOCKLIST = %w[plato socrates].to_set.freeze

    def initialize(dataset:, minimum_similarity: 0.8)
      validate_dataset!(dataset)
      validate_minimum_similarity!(minimum_similarity)
      @minimum_similarity = minimum_similarity.to_f
      @examples = examples_from(dataset)
    end

    def retrieve(query)
      query_terms = terms(query)
      return if query_terms.empty?

      query_terms.length == 1 ? retrieve_single_term(query_terms) : retrieve_by_similarity(query_terms)
    end

    private

    def validate_dataset!(dataset)
      raise ArgumentError, 'dataset must respond to records' unless dataset.respond_to?(:records)
    end

    def validate_minimum_similarity!(minimum_similarity)
      valid = minimum_similarity.is_a?(Numeric) && minimum_similarity.finite? &&
              minimum_similarity >= 0.0 && minimum_similarity <= 1.0
      raise ArgumentError, 'minimum_similarity must be between 0 and 1' unless valid
    end

    def examples_from(dataset)
      dataset.records.flat_map do |record|
        record.fetch(:messages).each_cons(2).filter_map { |user, assistant| example_for(user, assistant) }
      end
    end

    def example_for(user, assistant)
      return unless user.fetch(:role) == 'user' && assistant.fetch(:role) == 'assistant'

      question = user.fetch(:content)
      answer = assistant.fetch(:content)
      { question: question, answer: answer, terms: terms(question), answer_terms: terms(answer) }
    end

    def retrieve_single_term(query_terms)
      exact = @examples.select { |example| example[:terms] == query_terms }
      return result_for(exact, query_terms) unless exact.empty?
      return if ANSWER_ONLY_BLOCKLIST.include?(query_terms.first)

      retrieve_unique_answer_mention(query_terms)
    end

    def retrieve_unique_answer_mention(query_terms)
      mentioned = @examples.select { |example| example[:answer_terms].include?(query_terms.first) }
      return unless mentioned.length == 1

      result_for(mentioned, query_terms, similarity: similarity(query_terms, mentioned.first[:answer_terms]))
    end

    def retrieve_by_similarity(query_terms)
      ranked = @examples.map { |example| [similarity(query_terms, example[:terms]), example] }
                        .sort_by { |score, _example| -score }
      best_score, = ranked.first
      return if best_score < @minimum_similarity

      tied = ranked.take_while { |score, _example| score == best_score }.map(&:last)
      result_for(tied, query_terms, similarity: best_score)
    end

    def terms(text)
      raise ArgumentError, 'query must be a String' unless text.is_a?(String)

      text.downcase.scan(/[\p{L}\p{M}]+(?:['’][\p{L}\p{M}]+)*/u)
          .reject { |term| term.length == 1 || STOP_WORDS.include?(term) }
          .to_set
    end

    def similarity(left, right)
      return 0.0 if left.empty? || right.empty?

      (2.0 * (left & right).length) / (left.length + right.length)
    end

    def result_for(examples, _query_terms, similarity: 1.0)
      return if examples.empty?

      answers = examples.map { |example| example[:answer] }.uniq
      return unless answers.length == 1

      example = examples.first
      Retrieval.new(question: example[:question], answer: example[:answer], similarity: similarity)
    end
  end
end
