"""Test Supabase connection with credentials from .env file."""

import os
from pathlib import Path

# Load environment from .env file
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    from dotenv import load_dotenv
    load_dotenv(env_path)
    print(f"✓ Loaded .env file from {env_path}")
else:
    print(f"✗ .env file not found at {env_path}")

# Get Supabase credentials
supabase_url = os.getenv("SUPABASE_URL")
supabase_anon_key = os.getenv("SUPABASE_ANON_KEY")
supabase_service_role_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
database_url = os.getenv("DATABASE_URL")

print("\n=== Supabase Credentials Check ===")

# Check Supabase URL
if supabase_url:
    print(f"✓ SUPABASE_URL: {supabase_url[:20]}...")
else:
    print("✗ SUPABASE_URL: NOT SET")

# Check Supabase keys
if supabase_anon_key:
    print(f"✓ SUPABASE_ANON_KEY: {supabase_anon_key[:20]}...")
else:
    print("✗ SUPABASE_ANON_KEY: NOT SET")

if supabase_service_role_key:
    print(f"✓ SUPABASE_SERVICE_ROLE_KEY: {supabase_service_role_key[:20]}...")
else:
    print("✗ SUPABASE_SERVICE_ROLE_KEY: NOT SET")

# Check DATABASE_URL (should point to Supabase Postgres)
if database_url:
    print(f"✓ DATABASE_URL: {database_url[:40]}...")
else:
    print("✗ DATABASE_URL: NOT SET")

# Try to connect to Supabase
print("\n=== Testing Supabase Connection ===")

try:
    from supabase import create_client

    if supabase_url and supabase_anon_key:
        print(f"Connecting to Supabase...")
        client = create_client(supabase_url, supabase_anon_key)

        # Try a simple query
        result = client.table("auth.users").select("count", count="exact").execute()
        print(f"✓ Supabase connection successful!")
        print(f"  Auth users count: {result.count if hasattr(result, 'count') else 'N/A'}")
    else:
        print("✗ Cannot test - missing SUPABASE_URL or SUPABASE_ANON_KEY")

except ImportError:
    print("⚠ supabase package not installed. Install with: pip install supabase")
except Exception as e:
    print(f"✗ Supabase connection failed: {e}")

# Try to connect to Postgres
print("\n=== Testing Postgres Connection ===")

try:
    import psycopg

    if database_url:
        print("Connecting to Postgres...")
        conn = psycopg.connect(database_url)
        cur = conn.cursor()
        cur.execute("SELECT 1")
        cur.fetchone()
        cur.close()
        conn.close()
        print("✓ Postgres connection successful!")
    else:
        print("✗ Cannot test - DATABASE_URL not set")

except ImportError:
    print("⚠ psycopg package not installed. Install with: pip install psycopg")
except Exception as e:
    print(f"✗ Postgres connection failed: {e}")

print("\n=== Backend Settings Check ===")

# Check if backend can load settings
try:
    from app.core.config.settings import settings

    print(f"✓ Settings loaded successfully")
    print(f"  LLM Provider: {settings.llm_provider}")
    print(f"  Supabase URL configured: {'✓' if settings.supabase_url else '✗'}")
    print(f"  DB Pool Size: {settings.database_pool_size}")
except Exception as e:
    print(f"✗ Settings loading failed: {e}")

print("\n=== Summary ===")
print("Fix any '✗' items above before deploying to Render.")
