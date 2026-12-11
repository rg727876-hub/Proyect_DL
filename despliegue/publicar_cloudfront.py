"""Publica una prueba existente sin modificar el plan de la cuenta.

Se ejecuta en CloudShell con la sesión temporal del propietario. El argumento
es un JSON en base64 con los identificadores y un secreto de origen; no debe
guardarse en Git. Conserva el apagado configurado dentro de EC2.
"""
import base64
import json
import pathlib
import subprocess
import sys

cfg = json.loads(base64.b64decode(sys.argv[1]))
folder = pathlib.Path.home() / cfg['nombre']
folder.mkdir(exist_ok=True)
state_path = folder / 'publicacion.json'
state = json.loads(state_path.read_text()) if state_path.exists() else {}


def aws(service, *args):
    region = cfg['region'] if service == 'ec2' else 'us-east-1'
    result = subprocess.run(['aws', service, *args, '--region', region,
                             '--output', 'json', '--no-cli-pager'],
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return json.loads(result.stdout) if result.stdout.strip() else {}


assert aws('sts', 'get-caller-identity')['Account'] == '710249944369'
plan = aws('freetier', 'get-account-plan-state')
assert plan['accountPlanType'] == 'FREE' and plan['accountPlanStatus'] == 'ACTIVE'
assert float(plan['accountPlanRemainingCredits']['amount']) >= 2
instance = aws('ec2', 'describe-instances', '--instance-ids', cfg['instancia'])['Reservations'][0]['Instances'][0]
assert instance['State']['Name'] == 'running'
assert cfg['grupo'] in [x['GroupId'] for x in instance['SecurityGroups']]
assert instance['PublicDnsName']
policies = aws('cloudfront', 'list-cache-policies', '--type', 'managed')['CachePolicyList']['Items']
cache = next(x['CachePolicy']['Id'] for x in policies if x['CachePolicy']['CachePolicyConfig']['Name'] == 'Managed-CachingDisabled')
policies = aws('cloudfront', 'list-origin-request-policies', '--type', 'managed')['OriginRequestPolicyList']['Items']
origin_policy = next(x['OriginRequestPolicy']['Id'] for x in policies if x['OriginRequestPolicy']['OriginRequestPolicyConfig']['Name'] == 'Managed-AllViewerExceptHostHeader')
prefix = aws('ec2', 'describe-managed-prefix-lists', '--filters', 'Name=prefix-list-name,Values=com.amazonaws.global.cloudfront.origin-facing')['PrefixLists'][0]['PrefixListId']
if 'id' not in state:
    distribution = {
        'CallerReference': cfg['nombre'] + '-publico',
        'Comment': 'Deepfake Peru - demostracion temporal G7',
        'Enabled': True, 'PriceClass': 'PriceClass_100',
        'HttpVersion': 'http2', 'IsIPV6Enabled': True,
        'Origins': {'Quantity': 1, 'Items': [{
            'Id': 'deepfake-ec2', 'DomainName': instance['PublicDnsName'],
            'CustomHeaders': {'Quantity': 1, 'Items': [{
                'HeaderName': 'X-Deepfake-Origin', 'HeaderValue': cfg['secreto_origen']}]},
            'CustomOriginConfig': {'HTTPPort': 80, 'HTTPSPort': 443,
                'OriginProtocolPolicy': 'http-only',
                'OriginSslProtocols': {'Quantity': 1, 'Items': ['TLSv1.2']},
                'OriginReadTimeout': 60, 'OriginKeepaliveTimeout': 5}}]},
        'DefaultCacheBehavior': {
            'TargetOriginId': 'deepfake-ec2', 'ViewerProtocolPolicy': 'redirect-to-https',
            'TrustedSigners': {'Enabled': False, 'Quantity': 0},
            'AllowedMethods': {'Quantity': 7,
                'Items': ['GET', 'HEAD', 'OPTIONS', 'PUT', 'POST', 'PATCH', 'DELETE'],
                'CachedMethods': {'Quantity': 2, 'Items': ['GET', 'HEAD']}},
            'Compress': True, 'CachePolicyId': cache,
            'OriginRequestPolicyId': origin_policy},
        'ViewerCertificate': {'CloudFrontDefaultCertificate': True},
        'Restrictions': {'GeoRestriction': {'RestrictionType': 'none', 'Quantity': 0}},
        'CustomErrorResponses': {'Quantity': 2, 'Items': [
            {'ErrorCode': 502, 'ErrorCachingMinTTL': 0},
            {'ErrorCode': 504, 'ErrorCachingMinTTL': 0}]}}
    config_path = folder / 'distribucion_privada.json'
    config_path.write_text(json.dumps(distribution))
    config_path.chmod(0o600)
    result = aws('cloudfront', 'create-distribution', '--distribution-config', 'file://' + str(config_path))['Distribution']
    state.update(id=result['Id'], dominio=result['DomainName'], estado=result['Status'])
    state_path.write_text(json.dumps(state, indent=2))
permissions = aws('ec2', 'describe-security-groups', '--group-ids', cfg['grupo'])['SecurityGroups'][0]['IpPermissions']
if not any(r.get('FromPort') == 80 and any(p['PrefixListId'] == prefix for p in r.get('PrefixListIds', [])) for r in permissions):
    aws('ec2', 'authorize-security-group-ingress', '--group-id', cfg['grupo'],
        '--ip-permissions', json.dumps([{'IpProtocol': 'tcp', 'FromPort': 80,
        'ToPort': 80, 'PrefixListIds': [{'PrefixListId': prefix,
        'Description': 'HTTP solo desde CloudFront'}]}]))
print(json.dumps(state), flush=True)
print('Plan de cuenta conservado: FREE ACTIVE. SSH sin cambios.', flush=True)
