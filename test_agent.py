# test_agent.py 
from agent import SimpleAgent

def main():    
    agent = SimpleAgent()    
    print("=== 简单的AI助手 ===")    
    print("输入'quit'退出\n")    
    while True:        
        user_input = input("你: ")        
        if user_input.lower() == 'quit':            
            break        
        response = agent.chat(user_input)        
        print(f"Agent: {response}\n")

if __name__ == "__main__":    
    main()
