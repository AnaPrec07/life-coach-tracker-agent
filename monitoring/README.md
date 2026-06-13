# Key Observability 

Because AI agents are non-deterministic and complex, observability is crucial for understanding, debugging, evaluating and improving their performance, safety and reliability. 

Key aspects of agent observability include monitoring and analyzing the follosing:
1. LLM interactions 
2. Tool usage
3. Agent behavior and reasoning
4. Performance
5. Security and safety 
6. Quality and evaluation

## Application Monitoring

Application monitoring in googe cloud provides both agent observability anda pplication observability. This service provides dashboards and topology maps that let you undestand the health and performance of your App Hub aplicaions, services and wekloads. It also generates and displayes metrics such as error rates and toekn usage for AI resoruces. to generate these metrics, Application monitoring filters and aggergates your trace data using aplication. specifif calbels and evens taht follow the opentelemtry genai smeangic conveitons. 

Application monitoring in google cloud provides bot agent observabiltiy anda pplication observaibility. 

The Application Monitoring dashboard for an application displays a list of the application's services and workloads, such as Gemini Enterprise apps, Gemini Enterprise Agent Platform agents and MCP servers.
You can identify agentic services and workloads by using the infrastructure type or the App Hub functional type. The functional type column is hidden by default.

## What is a trace

A trace is a timeline of requests as your agent responds to each query. A trace is composed of individual spans, which represent a single unit of work, like a function call or an interaction with an LLM, with the first span representing the overall request. Each span provides details about a specific operation, such as the operation's name, start and end times, and any relevant attributes, within the request. 


## Explored alternatives
I tried this, and I could not get it to work. I will, on the other hand, continue with the set up I previously had, which was apparently giving me some returns but to the incorrect project. 
https://docs.cloud.google.com/stackdriver/docs/instrumentation/ai-agent-adk

## I will try now with the one that says to save the conversation prompts






