require "set"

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
      raise ArgumentError, "dataset must respond to records" unless dataset.respond_to?(:records)
      unless minimum_similarity.is_a?(Numeric) && minimum_similarity.finite? &&
          minimum_similarity >= 0.0 && minimum_similarity <= 1.0
        raise ArgumentError, "minimum_similarity must be between 0 and 1"
      end

      @minimum_similarity = minimum_similarity.to_f
      @examples = dataset.records.flat_map do |record|
        record.fetch(:messages).each_cons(2).filter_map do |user, assistant|
          next unless user.fetch(:role) == "user" && assistant.fetch(:role) == "assistant"

          {
            question: user.fetch(:content),
            answer: assistant.fetch(:content),
            terms: terms(user.fetch(:content)),
            answer_terms: terms(assistant.fetch(:content))
          }
        end
      end
    end

    def retrieve(query)
      query_terms = terms(query)
      return if query_terms.empty?

      if query_terms.length == 1
        exact = @examples.select { |example| example[:terms] == query_terms }
        return result_for(exact, query_terms) unless exact.empty?
        return if ANSWER_ONLY_BLOCKLIST.include?(query_terms.first)

        mentioned = @examples.select { |example| example[:answer_terms].include?(query_terms.first) }
        if mentioned.length == 1
          example = mentioned.first
          return result_for(mentioned, query_terms,
            similarity: similarity(query_terms, example[:answer_terms]))
        end

        return
      end

      ranked = @examples.map do |example|
        [similarity(query_terms, example[:terms]), example]
      end.sort_by { |score, _example| -score }
      best_score, best = ranked.first
      return if best_score < @minimum_similarity

      tied = ranked.take_while { |score, _example| score == best_score }.map(&:last)
      result_for(tied, query_terms, similarity: best_score)
    end

    private

    def terms(text)
      raise ArgumentError, "query must be a String" unless text.is_a?(String)
      text.downcase.scan(/[\p{L}\p{M}]+(?:['’][\p{L}\p{M}]+)*/u)
        .reject { |term| term.length == 1 || STOP_WORDS.include?(term) }
        .to_set
    end

    def similarity(left, right)
      return 0.0 if left.empty? || right.empty?
      (2.0 * (left & right).length) / (left.length + right.length)
    end

    def result_for(examples, query_terms, similarity: 1.0)
      return if examples.empty?
      answers = examples.map { |example| example[:answer] }.uniq
      return unless answers.length == 1

      example = examples.first
      Retrieval.new(question: example[:question], answer: example[:answer], similarity: similarity)
    end
  end
end
