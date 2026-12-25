"""
Insert Acmetyress company information into Qdrant vector database.

This script:
1. Splits the text into meaningful chunks
2. Generates embeddings using OpenAI (text-embedding-3-small)
3. Inserts into Qdrant collection "acmetyres" with HNSW configuration
4. Ensures compatibility with the retrieval system in main.py
"""

import os
import uuid
import logging
from typing import List, Dict, Any
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    CollectionStatus,
    OptimizersConfigDiff,
    HnswConfigDiff,
)
import openai as openai_client

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger("acmetyres-insert")

# Configuration
QDRANT_URL = os.getenv("QDRANT_URL")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
COLLECTION_NAME = "acmetyres"
EMBEDDING_MODEL = "text-embedding-3-small"  # Must match main.py

# Initialize clients
if not QDRANT_URL:
    raise ValueError("QDRANT_URL environment variable is required")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY environment variable is required")

qdrant_client = QdrantClient(url=QDRANT_URL)
openai_client.api_key = OPENAI_API_KEY

# Text to insert
ACMETYRESS_TEXT = """Acmetyress – Company Overview & Services

About Acmetyress
Acmetyress is a premium chauffeur service provider in Saudi Arabia, founded with a vision to transform transportation by combining luxury, technology, and personalized service. The company's mission is to deliver premium chauffeur services that exceed expectations, ensuring every ride is seamless and sophisticated.

Contact Information

Phone: +966 55 872 8988

Email: user@example.com

Website: www.acmetyress.com

Headquarters: Prince Turki Ibn Abdulaziz al awwal Road, Al Mohammadiyah, P.O. Box 6251, 12362 Riyadh, Saudi Arabia.

Core Services
Acmetyress offers a comprehensive range of luxury transportation services:

Luxury Airport Transfers

Description: Stress-free, punctual, and luxurious rides to and from the airport.

Features: Real-time flight tracking, meet & greet service, 24/7 availability, and fixed, transparent pricing.

Ideal For: Business travelers, tourists, families, and VIPs.

Hourly Chauffeur Service

Description: A dedicated chauffeur and vehicle for ultimate flexibility, booked by the hour.

Features: Multi-stop itineraries, on-demand service, and a minimum booking of 2 hours.

Ideal For: Business meetings, city tours, shopping, personal errands, and special events.

Full-Day Chauffeur Service

Description: A dedicated chauffeur and vehicle for up to 12 hours.

Features: A flexible, multi-stop itinerary for an entire day without the need for multiple bookings.

Ideal For: Business executives with back-to-back meetings, tourists exploring the city, and special occasions like weddings.

City-to-City Transportation

Description: Comfortable and luxurious long-distance travel between major cities.

Features: Door-to-door convenience, fixed pricing, and flexible scheduling.

Popular Routes: Riyadh to Jeddah, Jeddah to Mecca & Medina, Dammam to Riyadh, and Al Khobar to Bahrain. Custom routes are available.

Event Transport Solutions

Description: Seamless luxury transportation solutions for corporate and social events.

Features: Dedicated event coordinators, multi-destination transfers, on-site logistics support, and a fleet for any group size.

Ideal For: Corporate conferences, gala dinners, weddings, VIP events, and sports tournaments.

The Acmetyress Fleet
Acmetyress maintains a diverse fleet of luxury vehicles to suit every need and occasion:

Comfort Class: Lexus ES 350 or Ford Taurus (3 passengers, 2 luggage)

First Class: Mercedes Benz S-Class (3 passengers, 2 luggage)

Business Class: Mercedes Benz E-Class (3 passengers, 2 luggage)

Luxury SUVs: GMC Yukon or similar

Comfort Van: Chevrolet Tahoe (9 passengers, 2 luggage)

Mini Van Class: Mercedes-Benz Vito or V-Class (9 passengers, 4 luggage)

VIP Van Class: Mercedes-Benz Sprinter (9 passengers, 4 luggage)

Buses: Mercedes Bus or similar for large groups

Why Choose Acmetyress?

Professional Chauffeurs: Trained, insured, courteous, and English-speaking.

Luxury Fleet: A curated selection of high-end vehicles equipped with premium amenities.

Punctual & Reliable: On-time service guaranteed, with real-time tracking for airport transfers.

Seamless Booking: Easy online booking via website or mobile app.

24/7 Customer Support: Dedicated team available around the clock.

Fixed & Transparent Pricing: No hidden fees or surge pricing.

Global Presence: Serving major cities worldwide.

Booking
All services can be booked directly through the Acmetyress online platform:
Book Now

Additional Information

Blog: Acmetyress maintains a blog with articles on topics like the benefits of hiring a chauffeur, luxury event transportation, and travel tips for Saudi Arabia.

Company Profile: A detailed company profile PDF is available for download.

Achievements: Acmetyress has provided transportation for major events such as LEAP, IASTE Conference, and the Global Goals World Cup.

© 2025 Acmetyress."""


def get_embedding(text: str) -> List[float]:
    """
    Generate vector embedding using OpenAI.
    
    Args:
        text: Input text to embed
        
    Returns:
        List of float values representing the embedding vector
    """
    try:
        response = openai_client.embeddings.create(
            input=text,
            model=EMBEDDING_MODEL
        )
        return response.data[0].embedding
    except Exception as e:
        logger.error(f"Error generating embedding: {e}")
        raise


def split_text_into_chunks(text: str, max_chunk_size: int = 500) -> List[Dict[str, str]]:
    """
    Split text into meaningful chunks based on sections and paragraphs.
    
    Args:
        text: Full text to split
        max_chunk_size: Maximum characters per chunk
        
    Returns:
        List of dictionaries with 'text' and 'section' keys
    """
    chunks = []
    lines = text.split('\n')
    
    current_section = "General"
    current_chunk = ""
    
    for line in lines:
        line = line.strip()
        if not line:
            # Empty line - add to current chunk if it exists
            if current_chunk:
                current_chunk += "\n"
            continue
        
        # Detect section headers (lines that look like headings)
        # Headers are typically: short, start with capital, don't end with punctuation
        is_header = (
            len(line) < 100 and 
            line[0].isupper() and 
            not line.endswith(('.', ',', ':', ';', '!', '?')) and
            not any(char.isdigit() for char in line[:5])  # Not a numbered list
        )
        
        # Special case: lines that are all caps or have specific patterns
        if line.isupper() or (len(line) < 60 and line.count(' ') < 5):
            is_header = True
        
        if is_header and current_chunk:
            # Save current chunk before starting new section
            chunks.append({
                "text": current_chunk.strip(),
                "section": current_section
            })
            current_chunk = ""
            current_section = line
            continue
        
        if is_header:
            current_section = line
            continue
        
        # Add line to current chunk
        line_with_newline = "\n" + line if current_chunk else line
        
        if len(current_chunk) + len(line_with_newline) <= max_chunk_size:
            current_chunk += line_with_newline
        else:
            # Current chunk is full, save it and start new one
            if current_chunk:
                chunks.append({
                    "text": current_chunk.strip(),
                    "section": current_section
                })
            current_chunk = line
    
    # Add final chunk
    if current_chunk:
        chunks.append({
            "text": current_chunk.strip(),
            "section": current_section
        })
    
    return chunks


def create_collection_if_not_exists():
    """
    Create Qdrant collection with HNSW configuration if it doesn't exist.
    """
    try:
        # Check if collection exists
        collections = qdrant_client.get_collections()
        collection_names = [col.name for col in collections.collections]
        
        if COLLECTION_NAME in collection_names:
            logger.info(f"Collection '{COLLECTION_NAME}' already exists")
            # Get collection info to verify configuration
            collection_info = qdrant_client.get_collection(COLLECTION_NAME)
            logger.info(f"Collection vector size: {collection_info.config.params.vectors.size}")
            return
        else:
            logger.info(f"Creating collection '{COLLECTION_NAME}' with HNSW configuration")
            
            # Get embedding dimension for text-embedding-3-small (1536 dimensions)
            # First, generate a test embedding to get the dimension
            test_embedding = get_embedding("test")
            vector_size = len(test_embedding)
            logger.info(f"Detected embedding dimension: {vector_size}")
            
            # Create collection with HNSW configuration
            qdrant_client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE,  # Cosine similarity for semantic search
                ),
                optimizers_config=OptimizersConfigDiff(
                    indexing_threshold=20000,  # Index after 20k points
                ),
                hnsw_config=HnswConfigDiff(
                    m=16,  # Number of bi-directional links for each node (default: 16)
                    ef_construct=100,  # Size of dynamic candidate list (default: 100)
                    full_scan_threshold=10000,  # Use full scan if less than 10k points
                ),
            )
            logger.info(f"✅ Collection '{COLLECTION_NAME}' created successfully with HNSW")
            
    except Exception as e:
        logger.error(f"Error creating collection: {e}")
        raise


def insert_documents(chunks: List[Dict[str, str]]):
    """
    Insert document chunks into Qdrant with embeddings.
    
    Args:
        chunks: List of text chunks with section information
    """
    try:
        logger.info(f"Generating embeddings for {len(chunks)} chunks...")
        
        points = []
        for idx, chunk in enumerate(chunks):
            try:
                # Generate embedding
                embedding = get_embedding(chunk["text"])
                
                # Create point
                point = PointStruct(
                    id=str(uuid.uuid4()),
                    vector=embedding,
                    payload={
                        "text": chunk["text"],
                        "section": chunk["section"],
                        "chunk_index": idx,
                    }
                )
                points.append(point)
                
                if (idx + 1) % 10 == 0:
                    logger.info(f"Generated embeddings for {idx + 1}/{len(chunks)} chunks")
                    
            except Exception as e:
                logger.error(f"Error processing chunk {idx}: {e}")
                continue
        
        logger.info(f"Inserting {len(points)} points into Qdrant...")
        
        # Insert points in batches
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            qdrant_client.upsert(
                collection_name=COLLECTION_NAME,
                points=batch
            )
            logger.info(f"Inserted batch {i // batch_size + 1}/{(len(points) + batch_size - 1) // batch_size}")
        
        logger.info(f"✅ Successfully inserted {len(points)} points into collection '{COLLECTION_NAME}'")
        
    except Exception as e:
        logger.error(f"Error inserting documents: {e}")
        raise


def verify_insertion():
    """
    Verify that documents were inserted correctly.
    """
    try:
        collection_info = qdrant_client.get_collection(COLLECTION_NAME)
        points_count = collection_info.points_count
        logger.info(f"✅ Verification: Collection '{COLLECTION_NAME}' contains {points_count} points")
        
        # Test search
        test_query = "luxury airport transfers"
        test_embedding = get_embedding(test_query)
        
        results = qdrant_client.search(
            collection_name=COLLECTION_NAME,
            query_vector=test_embedding,
            limit=3,
        )
        
        logger.info(f"✅ Test search successful: Found {len(results)} results for query '{test_query}'")
        if results:
            logger.info(f"Top result: {results[0].payload.get('text', '')[:100]}...")
        
    except Exception as e:
        logger.error(f"Error verifying insertion: {e}")


def main():
    """
    Main function to insert Acmetyress information into Qdrant.
    """
    try:
        logger.info("=" * 60)
        logger.info("Acmetyress Knowledge Base Insertion Script")
        logger.info("=" * 60)
        
        # Step 1: Create collection if not exists
        logger.info("\n[Step 1] Creating/verifying collection...")
        create_collection_if_not_exists()
        
        # Step 2: Split text into chunks
        logger.info("\n[Step 2] Splitting text into chunks...")
        chunks = split_text_into_chunks(ACMETYRESS_TEXT, max_chunk_size=500)
        logger.info(f"Created {len(chunks)} chunks from text")
        
        # Step 3: Insert documents
        logger.info("\n[Step 3] Inserting documents into Qdrant...")
        insert_documents(chunks)
        
        # Step 4: Verify insertion
        logger.info("\n[Step 4] Verifying insertion...")
        verify_insertion()
        
        logger.info("\n" + "=" * 60)
        logger.info("✅ Insertion completed successfully!")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"❌ Error in main: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()

