import base64,json,subprocess,datetime,pathlib,ipaddress
import sys,urllib.request,hashlib
CFG=json.loads(base64.b64decode(sys.argv[1]))
bootstrap=urllib.request.urlopen(CFG.pop('bootstrap_url'),timeout=30).read()
assert hashlib.sha256(bootstrap).hexdigest()==CFG.pop('bootstrap_sha256'), 'Bootstrap distinto del revisado'
CFG['user_data']=bootstrap.decode('utf-8')
REGION=CFG['region'];NAME=CFG['nombre']
ipaddress.IPv4Address(CFG['ip_ssh'])
folder=pathlib.Path.home()/NAME;folder.mkdir(exist_ok=True)
state_path=folder/'estado.json'
state=json.loads(state_path.read_text()) if state_path.exists() else {'nombre':NAME,'region':REGION}
def save():state_path.write_text(json.dumps(state,indent=2))
def aws(*args):
    region='us-east-1' if args[0]=='freetier' else REGION
    result=subprocess.run(['aws',*args,'--region',region,'--output','json','--no-cli-pager'],capture_output=True,text=True)
    if result.returncode:raise RuntimeError(result.stderr.strip())
    return json.loads(result.stdout) if result.stdout.strip() else {}
identity=aws('sts','get-caller-identity')
assert identity['Account']=='710249944369','Cuenta distinta de la autorizada.'
plan=aws('freetier','get-account-plan-state')
assert plan['accountPlanType']=='FREE' and plan['accountPlanStatus']=='ACTIVE','No se inicia fuera del plan gratuito activo.'
assert float(plan['accountPlanRemainingCredits']['amount'])>=2,'Créditos insuficientes para la prueba.'
state['plan']=plan;save()
print('PLAN_VERIFICADO',plan['accountPlanType'],plan['accountPlanStatus'],plan['accountPlanRemainingCredits'],flush=True)
kind=aws('ec2','describe-instance-types','--instance-types','c7i-flex.large')['InstanceTypes'][0]
assert kind.get('FreeTierEligible') is True,'Tipo no marcado como elegible.'
assert kind['MemoryInfo']['SizeInMiB']==4096 and kind['VCpuInfo']['DefaultVCpus']==2
images=aws('ec2','describe-images','--owners','099720109477','--filters','Name=name,Values=ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*','Name=state,Values=available','Name=architecture,Values=x86_64')['Images']
image=sorted(images,key=lambda r:r['CreationDate'])[-1]
assert not image.get('ProductCodes'),'No se usa una AMI de pago de Marketplace.'
vpc=aws('ec2','describe-vpcs','--filters','Name=is-default,Values=true')['Vpcs'][0]['VpcId']
offers=aws('ec2','describe-instance-type-offerings','--location-type','availability-zone','--filters','Name=instance-type,Values=c7i-flex.large')['InstanceTypeOfferings']
zones={r['Location'] for r in offers}
subnets=aws('ec2','describe-subnets','--filters','Name=vpc-id,Values='+vpc,'Name=default-for-az,Values=true')['Subnets']
subnet=next(r for r in subnets if r['AvailabilityZone'] in zones and r['AvailableIpAddressCount']>0)
state.update(ami=image['ImageId'],imagen=image['Name'],vpc=vpc,subred=subnet['SubnetId']);save()
if 'key_name' not in state:
    pub=folder/'publica.pub';pub.write_text(CFG['clave_publica']+'\n')
    key=aws('ec2','import-key-pair','--key-name',NAME,'--public-key-material','fileb://'+str(pub))
    state['key_name']=key['KeyName'];save()
if 'security_group' not in state:
    sg=aws('ec2','create-security-group','--group-name',NAME,'--description','Prueba privada Deepfake Peru SSH solo operador','--vpc-id',vpc)
    state['security_group']=sg['GroupId'];save()
    permission=[dict(IpProtocol='tcp',FromPort=22,ToPort=22,IpRanges=[dict(CidrIp=CFG['ip_ssh']+'/32',Description='SSH operador autorizado')])]
    aws('ec2','authorize-security-group-ingress','--group-id',sg['GroupId'],'--ip-permissions',json.dumps(permission))
group=aws('ec2','describe-security-groups','--group-ids',state['security_group'])['SecurityGroups'][0]
assert len(group['IpPermissions'])==1
rule=group['IpPermissions'][0]
assert rule['IpProtocol']=='tcp' and rule['FromPort']==rule['ToPort']==22 and rule['IpRanges']==[dict(CidrIp=CFG['ip_ssh']+'/32',Description='SSH operador autorizado')]
userdata=folder/'user-data.sh';userdata.write_text(CFG['user_data'])
if 'instance_id' not in state:
    network=[dict(DeviceIndex=0,SubnetId=subnet['SubnetId'],Groups=[state['security_group']],AssociatePublicIpAddress=True,DeleteOnTermination=True)]
    disks=[dict(DeviceName=image['RootDeviceName'],Ebs=dict(VolumeSize=16,VolumeType='gp3',Encrypted=True,DeleteOnTermination=True))]
    tags=[dict(ResourceType=t,Tags=[dict(Key='Name',Value=NAME),dict(Key='Proyecto',Value='DeepfakePeru'),dict(Key='Uso',Value='Prueba2Horas')]) for t in ('instance','volume')]
    launched=aws('ec2','run-instances','--image-id',image['ImageId'],'--instance-type','c7i-flex.large','--key-name',state['key_name'],
        '--min-count','1','--max-count','1','--client-token',NAME,'--network-interfaces',json.dumps(network),
        '--block-device-mappings',json.dumps(disks),'--metadata-options','HttpTokens=required,HttpEndpoint=enabled,HttpPutResponseHopLimit=1',
        '--instance-initiated-shutdown-behavior','stop','--user-data','file://'+str(userdata),'--tag-specifications',json.dumps(tags))
    instance=launched['Instances'][0];state['instance_id']=instance['InstanceId'];state['lanzamiento_utc']=instance['LaunchTime'];save()
print('INSTANCIA_CREADA',json.dumps(state),flush=True)
print('ESTADO_GUARDADO',str(state_path),flush=True)
