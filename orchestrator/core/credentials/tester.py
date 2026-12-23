"""
n8n-Style Credential Testing Implementation
==========================================

Based on n8n's approach to credential testing:
- Make actual API calls to verify credentials work
- Test different authentication methods
- Provide detailed error messages
- Support various credential types
"""

import asyncio
import aiohttp
import asyncpg
import io
import redis
import paramiko
import json
import logging
from typing import Dict, Any, Optional
from datetime import datetime

from core.credentials.destinations import connect_address, http_destination, postgres_tls, ssh_socket
from core.llm.defaults import ANTHROPIC_KEY_PROBE_MODEL
from core.security.web_access import operator_host_async

logger = logging.getLogger(__name__)


class CredentialTester:
    """Test credentials using n8n-style validation"""

    def __init__(self):
        self.session = None
    
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def test_credential(self, credential_type: str, credential_data: Dict[str, Any]) -> Dict[str, Any]:
        """Test a credential based on its type"""
        
        test_methods = {
            'openai_api': self._test_openai,
            'anthropic_api': self._test_anthropic,
            'postgres_credentials': self._test_postgres,
            'postgres': self._test_postgres,  # Alias for n8n postgres type
            'postgreSql': self._test_postgres,  # Another n8n alias
            'redis_credentials': self._test_redis,
            'redis': self._test_redis,  # Alias for n8n redis type
            'github_api': self._test_github,
            'ssh_credentials': self._test_ssh,
            'generic_api': self._test_generic_api,
            'slack_api': self._test_slack,
            'slackApi': self._test_slack,  # Alias for n8n-style Slack credential name
            'discord_webhook': self._test_discord_webhook,
            'telegram_api': self._test_telegram,
            'aws_credentials': self._test_aws,
            'azure_credentials': self._test_azure,
            'google_cloud_credentials': self._test_google_cloud,
            'stripe_api': self._test_stripe,
            'paypal_api': self._test_paypal,
            'salesforce_oauth2': self._test_salesforce,
            'hubspot_api': self._test_hubspot,
            'datadog_api': self._test_datadog,
            'elasticsearch_credentials': self._test_elasticsearch,
            'mongodb_credentials': self._test_mongodb,
            'mysql_credentials': self._test_mysql,
            'mySql': self._test_mysql,  # Alias for n8n mysql type
            'docker_credentials': self._test_docker,
            'kubernetes_credentials': self._test_kubernetes,
            'sendgrid_api': self._test_sendgrid,
            'twilio_api': self._test_twilio,
            'gitlab_api': self._test_gitlab,
            'huggingface_api': self._test_huggingface,
            'oauth2_token': self._test_oauth2_token,
            'http_basic_auth': self._test_http_basic_auth,
            's3_credentials': self._test_s3,
            'xai_api': self._test_xai,
            'linkedInCommunityManagementOAuth2Api': self._test_linkedin_community,
        }
        
        if credential_type not in test_methods:
            return {
                'success': False,
                'message': f'No test method available for credential type: {credential_type}',
                'details': {'error': 'unsupported_type'}
            }
        
        try:
            return await test_methods[credential_type](credential_data)
        except Exception as e:
            logger.error(f"Credential test failed for {credential_type}: {e}")
            return {
                'success': False,
                'message': 'Credential test failed',
                'details': {'error_type': type(e).__name__}
            }
    
    @staticmethod
    def _policy_refusal(provider: str) -> Optional[Dict[str, Any]]:
        """PRD-284: refuse outbound LLM credential probes for providers blocked by install lock."""
        from core.llm.model_policy_install import check_install_provider

        allowed, reason = check_install_provider(provider)
        if not allowed:
            return {
                'success': False,
                'message': f'Blocked by install model policy: {reason}',
                'details': {'error': 'install_model_policy'},
            }
        return None

    async def _test_openai(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Test OpenAI API credentials"""
        if refusal := self._policy_refusal("openai"):
            return refusal
        api_key = data.get('api_key')
        base_url = data.get('base_url', 'https://api.openai.com/v1')

        if not api_key:
            return {'success': False, 'message': 'API key is required'}

        url = f"{base_url}/models"
        headers = {'Authorization': f'Bearer {api_key}'}
        destination = await http_destination(url, headers)
        if destination.refusal:
            return {'success': False, 'message': f'Invalid base_url: {destination.refusal}'}

        async with self.session.get(destination.url, **destination.options) as response:
            if response.status == 200:
                models = await response.json()
                return {
                    'success': True,
                    'message': f'OpenAI API connection successful. Found {len(models.get("data", []))} models.',
                    'details': {
                        'models_count': len(models.get("data", [])),
                        'organization': models.get('organization', 'Unknown')
                    }
                }
            else:
                error_text = await response.text()
                return {
                    'success': False,
                    'message': f'OpenAI API test failed: {response.status} - {error_text}',
                    'details': {'status_code': response.status, 'error': error_text}
                }
    
    async def _test_anthropic(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Test Anthropic API credentials"""
        if refusal := self._policy_refusal("anthropic"):
            return refusal
        api_key = data.get('api_key')
        base_url = data.get('base_url', 'https://api.anthropic.com')

        if not api_key:
            return {'success': False, 'message': 'API key is required'}

        url = f"{base_url}/v1/messages"
        headers = {
            'x-api-key': api_key,
            'anthropic-version': '2023-06-01',
            'content-type': 'application/json'
        }
        destination = await http_destination(url, headers)
        if destination.refusal:
            return {'success': False, 'message': f'Invalid base URL: {destination.refusal}'}

        # Test with a simple message
        payload = {
            'model': ANTHROPIC_KEY_PROBE_MODEL,
            'max_tokens': 10,
            'messages': [{'role': 'user', 'content': 'Hello'}]
        }

        async with self.session.post(destination.url, json=payload, **destination.options) as response:
            if response.status == 200:
                result = await response.json()
                return {
                    'success': True,
                    'message': 'Anthropic API connection successful',
                    'details': {
                        'model': result.get('model', 'Unknown'),
                        'usage': result.get('usage', {})
                    }
                }
            else:
                error_text = await response.text()
                return {
                    'success': False,
                    'message': f'Anthropic API test failed: {response.status} - {error_text}',
                    'details': {'status_code': response.status, 'error': error_text}
                }
    
    async def _test_postgres(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Test PostgreSQL connection"""
        host = data.get('host', 'localhost')
        port = data.get('port', 5432)
        database = data.get('database')
        user = data.get('user')
        password = data.get('password')
        ssl_mode = data.get('ssl_mode') or data.get('ssl') or 'prefer'  # disable, allow, prefer, require, verify-ca, verify-full
        allow_unauthorized = data.get('allowUnauthorizedCerts', False)
        
        if not all([host, database, user, password]):
            return {'success': False, 'message': 'Host, database, user, and password are required'}
        
        try:
            # The outbound guard: on a shared server, connect to the checked address only.
            target = await operator_host_async(str(host), int(port))
            if not target.ok:
                return {'success': False, 'message': f'Invalid host: {target.reason}'}
            # TLS (if any) is named for the host, not the address connected to.
            conn = await asyncpg.connect(
                host=connect_address(target),
                port=int(port),
                database=database,
                user=user,
                password=password,
                ssl=postgres_tls(ssl_mode, allow_unauthorized, target.host)
            )
            
            # Test query
            version = await conn.fetchval('SELECT version()')
            await conn.close()
            
            return {
                'success': True,
                'message': f'PostgreSQL connection successful',
                'details': {
                    'version': version,
                    'host': host,
                    'database': database
                }
            }
        except Exception as e:
            return {
                'success': False,
                'message': f'PostgreSQL connection failed: {str(e)}',
                'details': {'error': str(e)}
            }
    
    async def _test_redis(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Test Redis connection"""
        host = data.get('host', 'localhost')
        port = data.get('port', 6379)
        password = data.get('password')
        database = data.get('database', 0)
        
        try:
            # The outbound guard: on a shared server, connect to the checked address only.
            target = await operator_host_async(str(host), int(port))
            if not target.ok:
                return {'success': False, 'message': f'Invalid host: {target.reason}'}
            r = redis.Redis(
                host=connect_address(target),
                port=int(port),
                password=password,
                db=int(database),
                decode_responses=True
            )
            
            # Test with PING
            pong = r.ping()
            info = r.info()
            
            return {
                'success': True,
                'message': 'Redis connection successful',
                'details': {
                    'ping': pong,
                    'version': info.get('redis_version', 'Unknown'),
                    'memory_used': info.get('used_memory_human', 'Unknown')
                }
            }
        except Exception as e:
            return {
                'success': False,
                'message': f'Redis connection failed: {str(e)}',
                'details': {'error': str(e)}
            }
    
    async def _test_github(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Test GitHub API credentials"""
        access_token = data.get('access_token')
        
        if not access_token:
            return {'success': False, 'message': 'Access token is required'}
        
        url = 'https://api.github.com/user'
        headers = {'Authorization': f'Bearer {access_token}'}
        
        async with self.session.get(url, headers=headers) as response:
            if response.status == 200:
                user_data = await response.json()
                return {
                    'success': True,
                    'message': f'GitHub API connection successful. Authenticated as {user_data.get("login", "Unknown")}',
                    'details': {
                        'username': user_data.get('login'),
                        'name': user_data.get('name'),
                        'email': user_data.get('email'),
                        'public_repos': user_data.get('public_repos', 0)
                    }
                }
            else:
                error_text = await response.text()
                return {
                    'success': False,
                    'message': f'GitHub API test failed: {response.status} - {error_text}',
                    'details': {'status_code': response.status, 'error': error_text}
                }
    
    async def _test_ssh(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Test SSH connection"""
        host = data.get('host')
        port = data.get('port', 22)
        username = data.get('username')
        password = data.get('password')
        private_key = data.get('private_key')
        auth_method = data.get('auth_method', 'password')

        if not all([host, username]):
            return {'success': False, 'message': 'Host and username are required'}

        try:
            from core.security.ssh_host_keys import apply_trust_on_first_use_policy

            # The outbound guard checks every address the host resolves to; on a shared
            # server the connection goes to the checked one (the host key stays the name's).
            target = await operator_host_async(str(host), int(port))
            if not target.ok:
                return {'success': False, 'message': f'SSH connections to this host are not allowed: {target.reason}'}
            ssh = paramiko.SSHClient()
            # CodeQL py/paramiko-missing-host-key-validation: trust on first use, as exec_shell.
            apply_trust_on_first_use_policy(ssh)

            if auth_method == 'password' and password:
                ssh.connect(host, port=int(port), username=username, password=password, sock=ssh_socket(target))
            elif auth_method == 'key' and private_key:
                # Never read key files from user-provided paths (arbitrary file read risk)
                # Always treat private_key as inline PEM content
                key = paramiko.RSAKey.from_private_key(io.StringIO(private_key))
                ssh.connect(host, port=int(port), username=username, pkey=key, sock=ssh_socket(target))
            else:
                return {'success': False, 'message': 'Invalid authentication method or missing credentials'}
            
            # Test command
            stdin, stdout, stderr = ssh.exec_command('echo "SSH test successful"')
            output = stdout.read().decode().strip()
            ssh.close()
            
            return {
                'success': True,
                'message': 'SSH connection successful',
                'details': {
                    'host': host,
                    'port': port,
                    'username': username,
                    'test_output': output
                }
            }
        except Exception as e:
            return {
                'success': False,
                'message': f'SSH connection failed: {str(e)}',
                'details': {'error': str(e)}
            }
    
    async def _test_generic_api(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Test generic API credentials"""
        api_key = data.get('api_key')
        base_url = data.get('base_url')
        auth_method = data.get('auth_method', 'header')
        header_name = data.get('header_name', 'X-API-Key')

        if not api_key:
            return {'success': False, 'message': 'API key is required'}

        if not base_url:
            return {'success': False, 'message': 'Base URL is required for testing'}

        headers = {}
        params = {}

        if auth_method == 'header':
            headers[header_name] = api_key
        elif auth_method == 'query':
            params['api_key'] = api_key
        elif auth_method == 'bearer':
            headers['Authorization'] = f'Bearer {api_key}'

        destination = await http_destination(base_url, headers)
        if destination.refusal:
            return {'success': False, 'message': f'Invalid base_url: {destination.refusal}'}

        try:
            async with self.session.get(destination.url, params=params, **destination.options) as response:
                if response.status in [200, 201, 202]:
                    return {
                        'success': True,
                        'message': f'Generic API connection successful (Status: {response.status})',
                        'details': {
                            'status_code': response.status,
                            'auth_method': auth_method,
                            'base_url': base_url
                        }
                    }
                else:
                    error_text = await response.text()
                    return {
                        'success': False,
                        'message': f'Generic API test failed: {response.status} - {error_text}',
                        'details': {'status_code': response.status, 'error': error_text}
                    }
        except Exception as e:
            return {
                'success': False,
                'message': f'Generic API test failed: {str(e)}',
                'details': {'error': str(e)}
            }
    
    # Additional test methods for other credential types...
    async def _test_slack(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Test Slack API credentials"""
        access_token = (
            data.get('access_token') or
            data.get('accessToken') or
            data.get('token') or
            data.get('bot_token')
        )
        
        if not access_token:
            available_keys = ", ".join(sorted(list(data.keys())))
            return {
                'success': False,
                'message': f'Access token is required. Available fields: {available_keys}'
            }
        
        url = 'https://slack.com/api/auth.test'
        headers = {'Authorization': f'Bearer {access_token}'}
        
        async with self.session.get(url, headers=headers) as response:
            if response.status == 200:
                result = await response.json()
                if result.get('ok'):
                    return {
                        'success': True,
                        'message': f'Slack API connection successful. Bot: {result.get("user", "Unknown")}',
                        'details': result
                    }
                else:
                    return {
                        'success': False,
                        'message': f'Slack API test failed: {result.get("error", "Unknown error")}',
                        'details': result
                    }
            else:
                error_text = await response.text()
                return {
                    'success': False,
                    'message': f'Slack API test failed: {response.status} - {error_text}',
                    'details': {'status_code': response.status, 'error': error_text}
                }
    
    async def _test_discord_webhook(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Test Discord webhook"""
        webhook_url = data.get('webhook_url')

        if not webhook_url:
            return {'success': False, 'message': 'Webhook URL is required'}

        destination = await http_destination(webhook_url)
        if destination.refusal:
            return {'success': False, 'message': f'Invalid webhook_url: {destination.refusal}'}

        payload = {
            'content': '🔧 Credential test from Automatos AI Platform',
            'embeds': [{
                'title': 'Credential Test',
                'description': 'This is a test message to verify webhook connectivity',
                'color': 0x00ff00,
                'timestamp': datetime.utcnow().isoformat()
            }]
        }
        
        async with self.session.post(destination.url, json=payload, **destination.options) as response:
            if response.status == 204:
                return {
                    'success': True,
                    'message': 'Discord webhook test successful',
                    'details': {'status_code': response.status}
                }
            else:
                error_text = await response.text()
                return {
                    'success': False,
                    'message': f'Discord webhook test failed: {response.status} - {error_text}',
                    'details': {'status_code': response.status, 'error': error_text}
                }
    
    async def _test_telegram(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Test Telegram Bot API"""
        bot_token = data.get('bot_token')
        
        if not bot_token:
            return {'success': False, 'message': 'Bot token is required'}
        
        url = f'https://api.telegram.org/bot{bot_token}/getMe'
        
        async with self.session.get(url) as response:
            if response.status == 200:
                result = await response.json()
                if result.get('ok'):
                    bot_info = result.get('result', {})
                    return {
                        'success': True,
                        'message': f'Telegram Bot API connection successful. Bot: @{bot_info.get("username", "Unknown")}',
                        'details': bot_info
                    }
                else:
                    return {
                        'success': False,
                        'message': f'Telegram API test failed: {result.get("description", "Unknown error")}',
                        'details': result
                    }
            else:
                error_text = await response.text()
                return {
                    'success': False,
                    'message': f'Telegram API test failed: {response.status} - {error_text}',
                    'details': {'status_code': response.status, 'error': error_text}
                }
    
    # Placeholder methods for other credential types
    async def _test_aws(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {'success': False, 'message': 'AWS credential testing not yet implemented'}
    
    async def _test_azure(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {'success': False, 'message': 'Azure credential testing not yet implemented'}
    
    async def _test_google_cloud(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {'success': False, 'message': 'Google Cloud credential testing not yet implemented'}
    
    async def _test_stripe(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {'success': False, 'message': 'Stripe credential testing not yet implemented'}
    
    async def _test_paypal(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {'success': False, 'message': 'PayPal credential testing not yet implemented'}
    
    async def _test_salesforce(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {'success': False, 'message': 'Salesforce credential testing not yet implemented'}
    
    async def _test_hubspot(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {'success': False, 'message': 'HubSpot credential testing not yet implemented'}
    
    async def _test_datadog(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {'success': False, 'message': 'Datadog credential testing not yet implemented'}
    
    async def _test_elasticsearch(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {'success': False, 'message': 'Elasticsearch credential testing not yet implemented'}
    
    async def _test_mongodb(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {'success': False, 'message': 'MongoDB credential testing not yet implemented'}
    
    async def _test_mysql(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Test a MySQL connection, opened the way a MySQL database source opens it."""
        from modules.nl2sql.connection import mysql_connection_test
        return await asyncio.to_thread(mysql_connection_test, data)
    
    async def _test_docker(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {'success': False, 'message': 'Docker credential testing not yet implemented'}
    
    async def _test_kubernetes(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {'success': False, 'message': 'Kubernetes credential testing not yet implemented'}
    
    async def _test_sendgrid(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {'success': False, 'message': 'SendGrid credential testing not yet implemented'}
    
    async def _test_twilio(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {'success': False, 'message': 'Twilio credential testing not yet implemented'}
    
    async def _test_gitlab(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {'success': False, 'message': 'GitLab credential testing not yet implemented'}
    
    async def _test_huggingface(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Test Hugging Face API credentials"""
        if refusal := self._policy_refusal("huggingface"):
            return refusal
        # Hugging Face uses 'api_token' field name, but check all possible variations
        api_token = (
            data.get('api_token') or 
            data.get('api_key') or 
            data.get('token') or
            data.get('access_token')
        )
        
        if not api_token:
            # Log available keys for debugging
            available_keys = list(data.keys())
            logger.warning(f"Hugging Face test: No token found. Available keys: {available_keys}")
            return {'success': False, 'message': f'API token is required. Available fields: {", ".join(available_keys)}'}
        
        # Clean token (remove whitespace)
        api_token = api_token.strip()
        
        # Validate token format (should start with hf_)
        if not api_token.startswith('hf_'):
            logger.warning(f"Hugging Face token doesn't start with 'hf_': {api_token[:10]}...")
            # Don't fail here, some tokens might be valid without the prefix
        
        # Log token prefix for debugging (first 10 chars only)
        token_prefix = api_token[:10] + '...' if len(api_token) > 10 else '***'
        logger.debug(f"Testing Hugging Face API with token: {token_prefix}")
        
        # Hugging Face API test endpoint (updated to whoami-v2)
        url = 'https://huggingface.co/api/whoami-v2'
        headers = {
            'Authorization': f'Bearer {api_token}',
            'Content-Type': 'application/json'
        }
        
        try:
            async with self.session.get(url, headers=headers) as response:
                response_text = await response.text()
                
                if response.status == 200:
                    try:
                        user_data = await response.json()
                        return {
                            'success': True,
                            'message': f'Hugging Face API connection successful. Authenticated as {user_data.get("name", "Unknown")}',
                            'details': {
                                'username': user_data.get('name'),
                                'email': user_data.get('email'),
                                'type': user_data.get('type'),  # user, org, etc.
                                'canPay': user_data.get('canPay', False),
                                'orgs': user_data.get('orgs', [])
                            }
                        }
                    except Exception as e:
                        logger.error(f"Failed to parse Hugging Face response: {e}")
                        return {
                            'success': False,
                            'message': f'Hugging Face API returned 200 but response parsing failed: {str(e)}',
                            'details': {'status_code': response.status, 'raw_response': response_text[:200]}
                        }
                elif response.status == 401:
                    # Try to get error details from response
                    try:
                        error_data = await response.json()
                        error_msg = error_data.get('error', 'Invalid API token')
                    except Exception:
                        error_msg = response_text[:200] if response_text else 'Invalid API token'
                    
                    logger.warning(f"Hugging Face API authentication failed: {error_msg}")
                    return {
                        'success': False,
                        'message': f'Hugging Face API authentication failed: {error_msg}',
                        'details': {'status_code': response.status, 'error': error_msg}
                    }
                else:
                    logger.error(f"Hugging Face API test failed with status {response.status}: {response_text[:200]}")
                    return {
                        'success': False,
                        'message': f'Hugging Face API test failed: {response.status} - {response_text[:200]}',
                        'details': {'status_code': response.status, 'error': response_text[:200]}
                    }
        except Exception as e:
            logger.error(f"Hugging Face API test exception: {e}")
            return {
                'success': False,
                'message': f'Hugging Face API test failed: {str(e)}',
                'details': {'error': str(e), 'type': type(e).__name__}
            }
    
    async def _test_oauth2_token(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {'success': False, 'message': 'OAuth2 token testing not yet implemented'}
    
    async def _test_http_basic_auth(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {'success': False, 'message': 'HTTP Basic Auth testing not yet implemented'}
    
    async def _test_s3(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {'success': False, 'message': 'S3 credential testing not yet implemented'}
    
    async def _test_linkedin_community(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Test LinkedIn Community Management API credentials"""
        access_token = data.get('access_token')
        organization_urn = data.get('organization_urn')

        if not access_token:
            return {'success': False, 'message': 'Access token is required'}
        if not organization_urn:
            return {'success': False, 'message': 'Organization URN is required'}

        headers = {
            'Authorization': f'Bearer {access_token}',
            'LinkedIn-Version': '202601',
            'X-Restli-Protocol-Version': '2.0.0',
        }

        async with self.session.get(
            'https://api.linkedin.com/rest/me',
            headers=headers,
        ) as response:
            if response.status == 200:
                profile = await response.json()
                name = profile.get('localizedFirstName', '')
                return {
                    'success': True,
                    'message': f'LinkedIn API connection successful. Authenticated as {name}.',
                    'details': {'organization_urn': organization_urn},
                }
            elif response.status == 401:
                return {
                    'success': False,
                    'message': 'Access token is invalid or expired. Generate a new one from LinkedIn Developer Portal.',
                    'details': {'status': 401},
                }
            else:
                return {
                    'success': False,
                    'message': f'LinkedIn API error: {response.status}',
                    'details': {'status': response.status},
                }

    async def _test_xai(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Test xAI/Grok API credentials"""
        if refusal := self._policy_refusal("grok"):
            return refusal
        api_key = data.get('api_key')
        
        if not api_key:
            return {'success': False, 'message': 'API key is required'}
        
        url = "https://api.x.ai/v1/models"
        headers = {'Authorization': f'Bearer {api_key}'}
        
        async with self.session.get(url, headers=headers) as response:
            if response.status == 200:
                models = await response.json()
                model_list = models.get("data", [])
                return {
                    'success': True,
                    'message': f'xAI API connection successful. Found {len(model_list)} models.',
                    'details': {
                        'models_count': len(model_list),
                        'models': [m.get('id') for m in model_list[:5]]
                    }
                }
            else:
                error_text = await response.text()
                return {
                    'success': False,
                    'message': f'xAI API error: {response.status}',
                    'details': {'status': response.status, 'error': error_text[:200]}
                }


# Usage example
async def test_credential_example():
    """Example of how to use the credential tester"""
    async with CredentialTester() as tester:
        # Test OpenAI credentials
        openai_data = {
            'api_key': 'sk-test-key',
            'base_url': 'https://api.openai.com/v1'
        }
        result = await tester.test_credential('openai_api', openai_data)
        print(f"OpenAI test result: {result}")
        
        # Test PostgreSQL credentials
        postgres_data = {
            'host': 'localhost',
            'port': 5432,
            'database': 'test_db',
            'user': 'test_user',
            'password': 'test_password'
        }
        result = await tester.test_credential('postgres_credentials', postgres_data)
        print(f"PostgreSQL test result: {result}")

if __name__ == "__main__":
    asyncio.run(test_credential_example())
