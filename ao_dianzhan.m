clear all 
clc
N=1;
tic
%     while N<11
Solution_no=100;    %种群数量  
M_Iter=2000;        %迭代次数
FJ=27;
dim=2*FJ+2;

%种群初始化
x(2:FJ+1)=xlsread('桂山数据.xlsx','A2:A28');
y(2:FJ+1)=xlsread('桂山数据.xlsx','B2:B28');
[~,Ir,~]=Current1();
% Ir=ones(1,FJ).*164.96;
popmax1=FJ+1;
popmin2=0;
popmax2=6000;
popmin3=1;
popmax3=6;
popmax=zeros(1,FJ);
for i=1:FJ
    popmax(i)=(popmax1-i)*i;
end
popmin=1;
for i = 1:Solution_no
%      for j=1:FJ
%          pop(i,j)=round(popmin+(popmax(j)-popmin)*rand);  %随机初始化电缆连接
%      end
%      for j=FJ+1:FJ+2
%          pop(i,j)=popmin2+(popmax2-popmin2)*rand;  %随机初始化变电站位置
%      end
%      for j=FJ+3:2*FJ+2
%          pop(i,j)=round(popmin3+(popmax3-popmin3)*rand);  %随机初始化电缆型号
%      end  
    [uu,vv,order,A1,ii1]=start();
    [S1] = mst2(uu,vv,order,Ir);
    for k1=1:FJ
        S3((find(A1(2,:)==k1+1)))=S1(k1);
    end
    for j=1:FJ
        pop(i,j)=order(j);  %由MST解初始化
    end
        pop(i,FJ+1)=3500;  %中心位置初始化
        pop(i,FJ+2)=3000;
        pop(i,FJ+3:2*FJ+2)=S3; 
end
pop0=pop;
%计算初始适应度值
fitness = zeros(1,Solution_no);
for i = 1:Solution_no
   [~,~,fitness(i),~,~,~,~,~]=  fit_ao(pop(i,:),Ir,x,y);
end
 [fitness, index]= sort(fitness);%排序
GBestF = fitness(1);%全局最优适应度值
for i = 1:Solution_no
    pop(i,:) = pop0(index(i),:);
end
curve=zeros(1,M_Iter);
GBestX  = pop(1,:);%全局最优位置
%-----------------------------
[bestfitness bestindex]=min(fitness);
zbest=pop(bestindex,:);   %全局最佳
gbest=pop;    %个体最佳
fitnessgbest=fitness;   %个体最佳适应度值
fitnesszbest=bestfitness;   %全局最佳适应度值
pop_new = pop;

alpha=0.1;
delta=0.1;
for t = 1: M_Iter
    %A0参数
    G2=2*rand()-1; % Eq. (16)
    G1=2*(1-(t/M_Iter));  % Eq. (17)
    to = 1:dim;
    u = .0265;
    r0 = 10;
    r = r0 +u*to;
    omega = .005;
    phi0 = 3*pi/2;
    phi = -omega*to+phi0;
    X = r .* sin(phi);  % Eq. (9)
    Y = r .* cos(phi); % Eq. (10)
    QF=2000^((2*rand()-1)/(1-M_Iter)^2); % Eq. (15)    
    
if t<=(1/10)*M_Iter       %-------------------------------------------------------------------------------------
  for  i=1:size(pop,1)
            if rand <0.5
                pop_new(i,:)=GBestX(1,:)*(1-t/M_Iter)+(mean(pop(:,:))-GBestX(1,:))*rand();% Eq. (3) and Eq. (4)
                for k5=1:FJ
                     pop_new(i,k5) = round(pop_new(i,k5));
                     if pop_new(i,k5)>popmax(k5)
                        pop_new(i,k5)=popmax(k5);
                     elseif pop_new(i,k5)<popmin
                            pop_new(i,k5)=popmin;
                     end     
                end
                for k5=FJ+1:FJ+2
                     if pop_new(i,k5)>popmax2
                        pop_new(i,k5)=popmax2;
                     elseif pop_new(i,k5)<popmin2
                           pop_new(i,k5)=popmin2;
                     end
                end        
                for k5=FJ+3:2*FJ+2
                    pop_new(i,k5) = round(pop_new(i,k5));
                    if pop_new(i,k5)>popmax3
                       pop_new(i,k5)=popmax3;
                    elseif pop_new(i,k5)<popmin3
                           pop_new(i,k5)=popmin3;                    
                    end                     
                end             
                        pop_new(i,FJ+1)=3500;  %中心位置初始化
                        pop_new(i,FJ+2)=3000;
                [~,~,fitness_new(i),~,~,~,~,~]=fit_ao(pop_new(i,:),Ir,x,y);
                if fitness_new(i)<fitness(i)
                   fitness(i)=fitness_new(i);
                   pop(i,:)=pop_new(i,:);
                end
            else
                %-------------------------------------------------------------------------------------
                pop_new(i,:)=GBestX(1,:).*Levy(dim)+pop((floor(Solution_no*rand()+1)),:)+(Y-X)*rand;       % Eq. (5)
                for k5=1:FJ
                     pop_new(i,k5) = round(pop_new(i,k5));
                     if pop_new(i,k5)>popmax(k5)
                        pop_new(i,k5)=popmax(k5);
                     elseif pop_new(i,k5)<popmin
                            pop_new(i,k5)=popmin;
                     end                      
                end
                for k5=FJ+1:FJ+2
                     if pop_new(i,k5)>popmax2
                        pop_new(i,k5)=popmax2;
                     elseif pop_new(i,k5)<popmin2
                           pop_new(i,k5)=popmin2;
                     end
                end                 
                for k5=FJ+3:2*FJ+2
                    pop_new(i,k5) = round(pop_new(i,k5));
                    if pop_new(i,k5)>popmax3
                       pop_new(i,k5)=popmax3;
                    elseif pop_new(i,k5)<popmin3
                           pop_new(i,k5)=popmin3;                    
                    end                     
                end                        
                        pop_new(i,FJ+1)=3500;  %中心位置初始化
                        pop_new(i,FJ+2)=3000;
                [~,~,fitness_new(i),~,~,~,~,~]=fit_ao(pop_new(i,:),Ir,x,y);
                if fitness_new(i)<fitness(i)
                   fitness(i)=fitness_new(i);
                   pop(i,:)=pop_new(i,:);
                end
            end
  end       %-------------------------------------------------------------------------------------
else
    for  i=1:size(pop,1)
            if rand<0.5
               pop_new(i,1:FJ)=(GBestX(1,1:FJ)-mean(pop(:,1:FJ)))*alpha-rand+(popmin+(popmax-popmin)*rand)*delta;
               pop_new(i,FJ+1:FJ+2)=(GBestX(1,FJ+1:FJ+2)-mean(pop(:,FJ+1:FJ+2)))*alpha-rand+(popmin2+(popmax2-popmin2)*rand)*delta;
               pop_new(i,FJ+3:2*FJ+2)=(GBestX(1,FJ+3:2*FJ+2)-mean(pop(:,FJ+3:2*FJ+2)))*alpha-rand+(popmin3+(popmax3-popmin3)*rand)*delta;
               for k5=1:FJ   
                     pop_new(i,k5) = round(pop_new(i,k5));
                     if pop_new(i,k5)>popmax(k5)
                        pop_new(i,k5)=popmax(k5);
                     elseif pop_new(i,k5)<popmin
                            pop_new(i,k5)=popmin;
                     end                      
                end
                for k5=FJ+1:FJ+2
%                      pop_new(i,k5)=(GBestX(1,:)-mean(pop))*alpha-rand+(popmin2+(popmax2-popmin2)*rand)*delta;
                     if pop_new(i,k5)>popmax2
                        pop_new(i,k5)=popmax2;
                     elseif pop_new(i,k5)<popmin2
                           pop_new(i,k5)=popmin2;
                     end
                end                
                for k5=FJ+3:2*FJ+2
%                     pop_new(i,k5)=(GBestX(1,:)-mean(pop))*alpha-rand+(popmin3+(popmax3-popmin3)*rand)*delta;
                    pop_new(i,k5) = round(pop_new(i,k5));
                    if pop_new(i,k5)>popmax3
                       pop_new(i,k5)=popmax3;
                    elseif pop_new(i,k5)<popmin3
                           pop_new(i,k5)=popmin3;                    
                    end                     
                end                         
                        pop_new(i,FJ+1)=3500;  %中心位置初始化
                        pop_new(i,FJ+2)=3000;
                [~,~,fitness_new(i),~,~,~,~,~]=fit_ao(pop_new(i,:),Ir,x,y);
                if fitness_new(i)<fitness(i)
                   fitness(i)=fitness_new(i);
                   pop(i,:)=pop_new(i,:);
                end
            else
                %-------------------------------------------------------------------------------------
                pop_new(i,:)=QF*GBestX(1,:)-(G2*pop(i,:)*rand)-G1.*Levy(dim)+rand*G2; % Eq. (14)
                for k5=1:FJ
                     pop_new(i,k5) = round(pop_new(i,k5));
                     if pop_new(i,k5)>popmax(k5)
                        pop_new(i,k5)=popmax(k5);
                     elseif pop_new(i,k5)<popmin
                            pop_new(i,k5)=popmin;
                     end                      
                end
                for k5=FJ+1:FJ+2
                     if pop_new(i,k5)>popmax2
                        pop_new(i,k5)=popmax2;
                     elseif pop_new(i,k5)<popmin2
                           pop_new(i,k5)=popmin2;
                     end
                end 
                for k5=FJ+3:2*FJ+2
                    pop_new(i,k5) = round(pop_new(i,k5));
                    if pop_new(i,k5)>popmax3
                       pop_new(i,k5)=popmax3;
                    elseif pop_new(i,k5)<popmin3
                           pop_new(i,k5)=popmin3;                    
                    end     
                end
                        pop_new(i,FJ+1)=3500;  %中心位置初始化
                        pop_new(i,FJ+2)=3000;
                [~,~,fitness_new(i),~,~,~,~,~]=fit_ao(pop_new(i,:),Ir,x,y);
                if fitness_new(i)<fitness(i)
                   fitness(i)=fitness_new(i);
                   pop(i,:)=pop_new(i,:);
                end
            end
     end
end
%     for i=1:Solution_no
%     [~,~,fitness_new(i),~,~,~,~,~] = fit_ao(pop_new(i,:),Ir,x,y);
%     end
    for i = 1:Solution_no
      if(fitness(i) < GBestF)
         GBestF = fitness(i);
         GBestX = pop(i,:);   
      end
    end        
    %-------------------------------------------------------------------------------------
    if mod(t,10)==0
        display(['At iteration ', num2str(t), ' the best solution fitness is ', num2str(GBestF),'     the  newfitness is ',num2str(fitness)]);
    end
    %排序更新
%    [fitness, index]= sort(fitness);%排序
%    for j = 1:Solution_no
%       pop(j,:) = pop(index(j),:);
%    end
   curve(t) = GBestF;  
end    
    %排序更新
    [fitness, index]= sort(fitness);%排序
    for j = 1:Solution_no
       pop(j,:) = pop(index(j),:);
    end
Best_pos =GBestX;
Best_score = curve(end);
BEST(N)=curve(end);
% [S2b,rb,~,Zb,Cb,Srb,Llb,LPb] = fit_ao(GBestX,Ir,x,y);
[S2b,rb,~,Zb(N),Cb(N),Srb,Llb(N),LPb(N)] = fit_ao(GBestX,Ir,x,y);
% figure(1)
figure(3*N-2)
plot(curve)
title(['适应度曲线 ' '终止次数=' num2str(M_Iter)]);
xlabel('进化代数');
ylabel('适应度')
box off
x(1)=GBestX(FJ+1);y(1)=GBestX(FJ+2);
% figure(2)
figure(3*N-1)
scatter(x(2:FJ+1),y(2:FJ+1),'r','*');
hold on;
scatter(x(1),y(1),'g','filled');
 for  ii=1:length(x)
 text(x(ii),y(ii),num2str(ii));
 end
 K=zeros(FJ+1,FJ+1);
for i=1:length(rb(1,:))
    K(rb(1,i),rb(2,i))=1;
end
T1=zeros(FJ+1,FJ+1);
a1=find(S2b==1);
b1=[];
for i=1:length(a1)
b1=[b1,(find(rb(2,:)==a1(i)+1))];
end
if ~isempty(b1)
for i=1:length(b1)
T1(rb(1,b1(i)),rb(2,b1(i)))=1;
end
end
gplot(T1,[x',y'],'b');
T2=zeros(FJ+1,FJ+1);
a2=find(S2b==2);
b2=[];
for i=1:length(a2)
b2=[b2,(find(rb(2,:)==a2(i)+1))];
end
if ~isempty(b2)
for i=1:length(b2)
T2(rb(1,b2(i)),rb(2,b2(i)))=1;
end
end
gplot(T2,[x',y'],'g');
T3=zeros(FJ+1,FJ+1);
a3=find(S2b==3);
b3=[];
for i=1:length(a3)
b3=[b3,(find(rb(2,:)==a3(i)+1))];
end
if ~isempty(b3)
for i=1:length(b3)
T3(rb(1,b3(i)),rb(2,b3(i)))=1;
end
end
gplot(T3,[x',y'],'m');
T4=zeros(FJ+1,FJ+1);
a4=find(S2b==4);
b4=[];
for i=1:length(a4)
b4=[b4,(find(rb(2,:)==a4(i)+1))];
end
if ~isempty(b4)
for i=1:length(b4)
T4(rb(1,b4(i)),rb(2,b4(i)))=1;
end
end
gplot(T4,[x',y'],'y');
T5=zeros(FJ+1,FJ+1);
a5=find(S2b==5);
b5=[];
for i=1:length(a5)
b5=[b5,(find(rb(2,:)==a5(i)+1))];
end
if ~isempty(b5)
for i=1:length(b5)
T5(rb(1,b5(i)),rb(2,b5(i)))=1;
end
end
gplot(T5,[x',y'],'r');
T6=zeros(FJ+1,FJ+1);
a6=find(S2b==6);
b6=[];
for i=1:length(a6)
b6=[b6,(find(rb(2,:)==a6(i)+1))];
end
if ~isempty(b6)
for i=1:length(b6)
T6(rb(1,b6(i)),rb(2,b6(i)))=1;
end
end
gplot(T6,[x',y'],'k');
for i=1:length(Srb)-1
Srb(i)=Srb(i+1);
end
% figure(3)
figure(3*N)
scatter(x(2:FJ+1),y(2:FJ+1),'r','*');
hold on;
scatter(x(1),y(1),'g','filled');
 for  ii=1:length(x)
 text(x(ii),y(ii),num2str(ii));
 end
 K=zeros(FJ+1,FJ+1);
for i=1:length(rb(1,:))
    K(rb(1,i),rb(2,i))=1;
end
T1=zeros(FJ+1,FJ+1);
a1=find(Srb==1);
b1=[];
for i=1:length(a1)
b1=[b1,(find(rb(2,:)==a1(i)+1))];
end
if ~isempty(b1)
for i=1:length(b1)
T1(rb(1,b1(i)),rb(2,b1(i)))=1;
end
end
gplot(T1,[x',y'],'b');
T2=zeros(FJ+1,FJ+1);
a2=find(Srb==2);
b2=[];
for i=1:length(a2)
b2=[b2,(find(rb(2,:)==a2(i)+1))];
end
if ~isempty(b2)
for i=1:length(b2)
T2(rb(1,b2(i)),rb(2,b2(i)))=1;
end
end
gplot(T2,[x',y'],'g');
T3=zeros(FJ+1,FJ+1);
a3=find(Srb==3);
b3=[];
for i=1:length(a3)
b3=[b3,(find(rb(2,:)==a3(i)+1))];
end
if ~isempty(b3)
for i=1:length(b3)
T3(rb(1,b3(i)),rb(2,b3(i)))=1;
end
end
gplot(T3,[x',y'],'m');
T4=zeros(FJ+1,FJ+1);
a4=find(Srb==4);
b4=[];
for i=1:length(a4)
b4=[b4,(find(rb(2,:)==a4(i)+1))];
end
if ~isempty(b4)
for i=1:length(b4)
T4(rb(1,b4(i)),rb(2,b4(i)))=1;
end
end
gplot(T4,[x',y'],'y');
T5=zeros(FJ+1,FJ+1);
a5=find(Srb==5);
b5=[];
for i=1:length(a5)
b5=[b5,(find(rb(2,:)==a5(i)+1))];
end
if ~isempty(b5)
for i=1:length(b5)
T5(rb(1,b5(i)),rb(2,b5(i)))=1;
end
end
gplot(T5,[x',y'],'r');
T6=zeros(FJ+1,FJ+1);
a6=find(Srb==6);
b6=[];
for i=1:length(a6)
b6=[b6,(find(rb(2,:)==a6(i)+1))];
end
if ~isempty(b6)
for i=1:length(b6)
T6(rb(1,b6(i)),rb(2,b6(i)))=1;
end
end
gplot(T6,[x',y'],'k');
%   N=N+1;
%   end
  toc
function o=Levy(d)
beta=1.5;
sigma=(gamma(1+beta)*sin(pi*beta/2)/(gamma((1+beta)/2)*beta*2^((beta-1)/2)))^(1/beta);
u=randn(1,d)*sigma;v=randn(1,d);step=u./abs(v).^(1/beta);
o=step;
end 