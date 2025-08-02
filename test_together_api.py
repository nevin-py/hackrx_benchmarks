#!/usr/bin/env python3
"""
Test script for Together API integration with BGE model
"""

import os
import time
from dotenv import load_dotenv
import together

def test_together_api():
    """Test the Together API with BGE model"""
    load_dotenv()
    
    api_key = os.getenv('TOGETHER_API_KEY')
    if not api_key or api_key == 'your_together_api_key_here':
        print("❌ Together API key not found or not set.")
        print("   Please add your Together API key to the .env file")
        print("   Format: TOGETHER_API_KEY=your_actual_api_key")
        return False
    
    print(f"✅ Together API key found: {api_key[:10]}...")
    
    # Test API connection
    try:
        together.api_key = api_key
        
        print("🔍 Testing BGE model with sample text...")
        test_text = "This is a test document for RAG retrieval system evaluation."
        
        start_time = time.time()
        response = together.Embeddings.create(
            input=test_text,
            model="BAAI/bge-large-en-v1.5"
        )
        end_time = time.time()
        
        print(f"✅ API call successful!")
        print(f"   Response type: {type(response)}")
        print(f"   Time taken: {end_time - start_time:.2f}s")
        
        # Try to extract embedding
        if isinstance(response, dict) and 'data' in response:
            embedding = response['data'][0]['embedding']
            print(f"   Embedding dimension: {len(embedding)}")
            print(f"   First 5 values: {embedding[:5]}")
        else:
            print(f"   Response structure: {response}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing Together API: {str(e)}")
        return False

if __name__ == "__main__":
    print("🚀 Testing Together API Integration for BGE Model")
    print("=" * 50)
    
    success = test_together_api()
    
    if success:
        print("\n✅ Together API test completed successfully!")
        print("   You can now run the full benchmark with BGE model.")
    else:
        print("\n❌ Together API test failed.")
        print("   Please check your API key and try again.")
