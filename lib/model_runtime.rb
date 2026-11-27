require "json"
require_relative "checkpoint"
require_relative "tokenizer"
require_relative "model_factory"
require_relative "text_generator"
require_relative "chat_session"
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
  def chat(input:$stdin,output:$stdout)
   generator=TextGenerator.new(model:@model,context_length:@config.fetch(:architecture).fetch(:context_length),seed:@config.fetch(:training).fetch(:seed)); chat_config=@config.fetch(:chat,{}); session=ChatSession.new(tokenizer:@tokenizer,generator:generator,context_length:@config.fetch(:architecture).fetch(:context_length),system_prompt:chat_config[:system_prompt])
   output.puts "Chat ready for model '#{@model_name}'. Commands: /help, /history, /reset, /exit"
   loop do
    output.print "You> "; line=input.gets; break unless line; message=line.strip; break if %w[/exit /quit exit quit].include?(message.downcase)
    case message.downcase
    when "/reset"; session.reset; output.puts "History cleared."; next
    when "/help"; output.puts "Commands: /help, /history, /reset, /exit"; next
    when "/history"; session.history.each { |entry| output.puts "#{entry[:role]}> #{entry[:content]}" }; next
    end
    next if message.empty?; output.puts "Assistant> #{session.reply(message)}"
   end
   output.puts "Bye."
  end
 end
end
