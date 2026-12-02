require "json"
require "yaml"
require_relative "checkpoint"
require_relative "tokenizer"
require_relative "model_factory"
require_relative "text_generator"
require_relative "chat_session"
require_relative "dataset"
require_relative "answer_retriever"
module NanoLLM
 class ModelRuntime
  MODEL_NAME_PATTERN = /\A[a-zA-Z0-9][a-zA-Z0-9._-]*\z/.freeze
  attr_reader :model_name,:model_dir,:tokenizer,:model,:config
  def initialize(model_name,root: File.expand_path("..",__dir__))
   unless model_name.is_a?(String) && MODEL_NAME_PATTERN.match?(model_name) && !%w[. ..].include?(model_name)
    raise ArgumentError,"invalid model name; use letters, digits, dots, underscores, or hyphens"
   end
   @model_name=model_name; @model_dir=File.join(root,"artefacts",model_name)
   config_path=File.join(@model_dir,"config.json"); tokenizer_path=File.join(@model_dir,"tokenizer.json"); checkpoint_path=File.join(@model_dir,"checkpoint.json")
   unless [config_path,tokenizer_path,checkpoint_path].all? { |p| File.file?(p) }
    raise ArgumentError,"model '#{model_name}' is not built; run bin/build #{model_name} first"
   end
   @config=JSON.parse(File.read(config_path), symbolize_names: true); @tokenizer=Tokenizer.load(tokenizer_path); @model=ModelFactory.build(tokenizer:@tokenizer,config:@config); Checkpoint.load(checkpoint_path,model:@model)
  end
  def chat(input:$stdin,output:$stdout,retrieval:nil,max_new_tokens:ChatSession::DEFAULT_MAX_NEW_TOKENS,response_size:nil,reset_each_message:false)
    unless retrieval.nil? || retrieval == true || retrieval == false
     raise ArgumentError,"retrieval must be true, false, or nil"
    end
    generator=TextGenerator.new(model:@model,context_length:@config.fetch(:architecture).fetch(:context_length),seed:@config.fetch(:training).fetch(:seed))
    chat_config=load_chat_config
    retrieval_config=chat_config.fetch(:retrieval,{})
     retrieval_enabled = retrieval.nil? ? retrieval_config.fetch(:enabled,false) : retrieval
     retriever = if retrieval_enabled
     train_path=File.join(@model_dir,"data","train.yml")
     raise ArgumentError,"chat retrieval is enabled but the training dataset is missing: #{train_path}" unless File.file?(train_path)
     AnswerRetriever.new(dataset:Dataset.load(train_path),
       minimum_similarity:retrieval_config.fetch(:minimum_similarity,0.8))
    end
    session=ChatSession.new(tokenizer:@tokenizer,generator:generator,
     max_new_tokens:max_new_tokens,
     response_size:response_size,
     reset_each_message:reset_each_message,
     context_length:@config.fetch(:architecture).fetch(:context_length),
     system_prompt:chat_config[:system_prompt],retriever:retriever,
     fallback_response:chat_config[:fallback_response])
   output.puts "Chat ready for model '#{@model_name}'. Commands: /help, /h, /history, /reset, /r, /exit, /q, \\q"
   loop do
    output.print "You> "; line=input.gets; break unless line; message=line.strip; break if %w[/exit /quit \q /q exit quit].include?(message.downcase)
    case message.downcase
    when "/reset"; session.reset; output.puts "History cleared."; next
    when "/help"; output.puts "Commands: /help, /history, /reset, /exit"; next
    when "/history"; session.history.each { |entry| output.puts "#{entry[:role]}> #{entry[:content]}" }; next
    end
    next if message.empty?; output.puts "Assistant> #{session.reply(message)}"
   end
   output.puts "Bye."
  end

  private

  def load_chat_config
   config_path=File.join(@model_dir,"config.yml")
   return @config.fetch(:chat,{}) unless File.file?(config_path)

   source_config=YAML.safe_load_file(config_path,permitted_classes:[],permitted_symbols:[],aliases:false)
   raise ArgumentError,"model source config must be a Hash" unless source_config.is_a?(Hash)
   source_chat=source_config.fetch("chat",{})
   raise ArgumentError,"chat config must be a Hash" unless source_chat.is_a?(Hash)
   @config.fetch(:chat,{}).merge(ModelFactory.symbolize_keys(source_chat))
  end
 end
end
