clear all 
clc
N=1;
tic
%    while N<10

Solution_no=100;    %种群数量  
sizepop=100;
M_Iter=1000;       %迭代次数
maxgen=1000;
FJ=27;
dim=2*FJ+2;
D=sqrt(6000^2+7000^2);
a=3;
l=0.1;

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
c1 = 2;
c2 = 2;
w=0.9;
Vmax1=50;
Vmin1=-50; 
% Vmax2=1000;
% Vmin2=-1000; 
% Vmax3=2;
% Vmin3=-2;
Vmax2=500;
Vmin2=-500; 
Vmax3=1;
Vmin3=-1;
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
        pop(i,FJ+1)=uu;  %中心位置初始化
        pop(i,FJ+2)=vv;
        pop(i,FJ+3:2*FJ+2)=S3; 
        V(i,1:FJ)=100*rand(1,FJ)-50; %随机初始化速度
        %V(i,FJ+1:FJ+2)=1000*rand(1,2)-500; 
        V(i,FJ+3:2*FJ+2)=2*rand(1,FJ)-1;
end
pop0=pop;
%计算初始适应度值
fitness = zeros(Solution_no,1);
for i = 1:Solution_no
   %[~,~,fitness(i),~,~,~,~,~]=  fit_ao(pop(i,:),Ir,x,y);
   [S2b{i},rb{i},fitness(i),~,~,~,~,~]=  fit_ao(pop(i,:),Ir,x,y);
   for k=1:length(rb{i}(1,:))
        K{i}(rb{i}(1,k),rb{i}(2,k))=S2b{i}(k);
        K{i}(rb{i}(2,k),rb{i}(1,k))=S2b{i}(k);
    end
end
 [fitness, index]= sort(fitness);%排序
GBestF = fitness(1);%全局最优适应度值
for i = 1:Solution_no
    pop(i,:) = pop0(index(i),:);
end
curve=zeros(1,M_Iter);
%GBestX  = pop(1,:);%全局最优位置
%-----------------------------
[bestfitness,bestindex]=min(fitness);
zbest=pop(bestindex,:);   %全局最佳
gbest=pop;    %个体最佳
fitnessgbest=fitness;   %个体最佳适应度值
fitnesszbest=bestfitness;   %全局最佳适应度值
pop_new = pop;
%%
alpha=0.1;
delta=0.1;
% z(1)=0.5;
for t = 1: M_Iter
    %A0参数
    G2=2*rand()-1; % Eq. (16)
%     G2=2*z(t)-1;
    G1=0.001;
    %G1=2*(1-(t/M_Iter));  % Eq. (17)
    to = 1:dim;
    u = .0265;
    r0 = 10;
    r = r0 +u*to;
    omega = .005;
    phi0 = 3*pi/2;
    phi = -omega*to+phi0;
    X = r .* sin(phi);  % Eq. (9)
    Y = r .* cos(phi); % Eq. (10)
    %QF=t^((2*rand()-1)/(1-M_Iter)^2); % Eq. (15)    
    QF=2000^((2*rand()-1)/(1-M_Iter)^2);
%     z(t+1)=sin(0.7*pi/z(t));
%% 
        for i=1:Solution_no
        Fit=zeros(1,Solution_no);
        dif=zeros(1,Solution_no);
        dif1=zeros(1,Solution_no);
        dif2=zeros(1,Solution_no);
        for j=1:sizepop
            if j==i
                dif(j)=0;
            else

            for p=1:FJ+1
                for q=p:FJ+1
                    if (K{i}(p,q)*K{j}(p,q)==0)&&(K{i}(p,q)+K{j}(p,q)>0)
                        dif1(j)=dif1(j)+1;%风机排布差异
                        if K{i}(p,q)~=K{j}(p,q)
                            dif2(j)=dif2(j)+1;%电缆选型差异
                        end
                    end
                end
            end
            dp(j)=sqrt((pop(i,FJ+1)-pop(j,FJ+1))^2+(pop(i,FJ+2)-pop(j,FJ+2))^2);
            %dif{i}(j)=dif{i}(j)/(2*(FJ+1))+dp/D;
            dif(j)=((dif1(j)-min(dif1))/(max(dif1)-min(dif1))+(dif2(j)-min(dif2))/(max(dif2)-min(dif2))+(dp(j)-min(dp))/(max(dp)-min(dp)))/a;
            end
            %Fit(j)=dif(j)*fitness(j);
            Fit(j)=dif(j)*(fitness(j)-fitness(i));

        end
        [~,ind]=sort(Fit);
        slbest(i,:)=pop(ind(2),:);
        dif=[];
        dif1=[];
        dif2=[];
        Fit=[];
        ind=[];
    end






fitness = zeros(Solution_no,1);
for i = 1:Solution_no
   %[~,~,fitness(i),~,~,~,~,~]=  fit_ao(pop(i,:),Ir,x,y);
   [S2b{i},rb{i},fitness(i),~,~,~,~,~]=  fit_ao(pop(i,:),Ir,x,y);
   for k=1:length(rb{i}(1,:))
        K{i}(rb{i}(1,k),rb{i}(2,k))=S2b{i}(k);
        K{i}(rb{i}(2,k),rb{i}(1,k))=S2b{i}(k);
    end
end
%%
if t>=l*M_Iter       %-------------------------------------------------------------------------------------
 %if rand<0.5
 guide=slbest;
 %guide=slbest;
 for  i=1:size(pop,1)
            V(i,:) = (1-t/M_Iter )*V(i,:) + c1*rand*(gbest(i,:) - pop(i,:))+c2*(guide(i,:) - pop(i,:))*rand;
%            V(i,:) = (1-t/M_Iter )*V(i,:) + c1*z(t+1)*(gbest(i,:) - pop(i,:))+c2*(zbest - pop(i,:))*z(t+1);
            V(i,find(V(i,1:FJ)>Vmax1))=Vmax1;
            V(i,find(V(i,1:FJ)<Vmin1))=Vmin1;
            V(i,find(V(i,FJ+1:FJ+2)>Vmax2)+FJ)=Vmax2;
            V(i,find(V(i,FJ+1:FJ+2)<Vmin2)+FJ)=Vmin2;
            V(i,find(V(i,FJ+3:2*FJ+2)>Vmax3)+FJ+2)=Vmax3;
            V(i,find(V(i,FJ+3:2*FJ+2)<Vmin3)+FJ+2)=Vmin3;
            if rand <1
                for m=1:FJ
                    pop(i,m)=round(pop(i,m)+V(i,m));
                end
                for m=FJ+1:FJ+2
                    pop(i,m)=pop(i,m)+V(i,m);
                end
                for m=FJ+3:2*FJ+2
                    pop(i,m)=round(pop(i,m)+V(i,m));
                end
%         end
                for k=1:FJ
                    if pop(i,k)>popmax(k)
                       pop(i,k)=popmax(k);
                    elseif pop(i,k)<popmin
                           pop(i,k)=popmin;
                    end       
                end
                for k=FJ+1:FJ+2
                    if pop(i,k)>popmax2
                       pop(i,k)=popmax2;
                    elseif pop(i,k)<popmin2
                           pop(i,k)=popmin2;
                    end
                end
                for k=FJ+3:2*FJ+2
                    if pop(i,k)>popmax3
                       pop(i,k)=popmax3;
                    elseif pop(i,k)<popmin3
                           pop(i,k)=popmin3;
                    end
                end        
                
          else
                %-------------------------------------------------------------------------------------
           %     pop(i,:)=zbest.*Levy(dim)+rand*pop((floor(Solution_no*rand()+1)),:)+(Y-X)*rand;   
                for m=1:FJ
                    pop(i,m)=round(pop(i,m)+V(i,m));
                end
                for m=FJ+1:FJ+2
                    pop(i,m)=pop(i,m)+V(i,m);
                end
                for m=FJ+3:2*FJ+2
                    pop(i,m)=round(pop(i,m)+V(i,m));
                end
%         end
                for k=1:FJ
                    if pop(i,k)>popmax(k)
                       pop(i,k)=popmax(k);
                    elseif pop(i,k)<popmin
                           pop(i,k)=popmin;
                    end       
                end
                for k=FJ+1:FJ+2
                    if pop(i,k)>popmax2
                       pop(i,k)=popmax2;
                    elseif pop(i,k)<popmin2
                           pop(i,k)=popmin2;
                    end
                end
                for k=FJ+3:2*FJ+2
                    if pop(i,k)>popmax3
                       pop(i,k)=popmax3;
                    elseif pop(i,k)<popmin3
                           pop(i,k)=popmin3;
                    end
                end
            end
            [S2b{i},rb{i},fitness(i),~,~,~,~,~]=fit_ao(pop(i,:),Ir,x,y);
            for k=1:length(rb{i}(1,:))
               K{i}(rb{i}(1,k),rb{i}(2,k))=S2b{i}(k);
               K{i}(rb{i}(2,k),rb{i}(1,k))=S2b{i}(k);
            end
            if fitness(i) < fitnessgbest(i)
               gbest(i,:) = pop(i,:);
               fitnessgbest(i) = fitness(i);
            end
            if fitness(i) < fitnesszbest
               zbest = pop(i,:);
               fitnesszbest = fitness(i);
            end      
 end
%GBestX=zbest ;
GBestF=fitnesszbest; 
 %-------------------------------------------------------------------------------------
else


%%
%粒子群优化

    guide=slbest;
   % pop=gbest;
   % fitness=fitnessgbest;
    for  i=1:size(pop,1)
            if rand<0
               pop_new(i,1:FJ)=(guide(i,1:FJ)-mean(pop(:,1:FJ)))*alpha-rand+(popmin+(popmax-popmin)*rand)*delta;
               pop_new(i,FJ+1:FJ+2)=(guide(i,FJ+1:FJ+2)-mean(pop(:,FJ+1:FJ+2)))*alpha-rand+(popmin2+(popmax2-popmin2)*rand)*delta;
               pop_new(i,FJ+3:2*FJ+2)=(guide(i,FJ+3:2*FJ+2)-mean(pop(:,FJ+3:2*FJ+2)))*alpha-rand+(popmin3+(popmax3-popmin3)*rand)*delta;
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
                [~,~,fitness_new(i),~,~,~,~,~]=fit_ao(pop_new(i,:),Ir,x,y);
                if fitness_new(i)<fitness(i)
                   fitness(i)=fitness_new(i);
                   pop(i,:)=pop_new(i,:);
                end
            else
                %-------------------------------------------------------------------------------------
                 pop_new(i,:)=QF*guide(i,:)-(G2*pop(i,:)*rand)-G1.*Levy(dim)+rand*G2; % Eq. (14)
%                  pop_new(i,:)=QF*GBestX(1,:)-(G2*pop(i,:)*(1+z(t+1))/2)-G1.*Levy(dim)+rand*G2;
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
                [S2b{i},rb{i},fitness_new(i),~,~,~,~,~]=fit_ao(pop_new(i,:),Ir,x,y);
                if fitness_new(i)<fitness(i)
                   fitness(i)=fitness_new(i);
                   pop(i,:)=pop_new(i,:);
                   for k=1:length(rb{i}(1,:))
                       K{i}(rb{i}(1,k),rb{i}(2,k))=S2b{i}(k);
                       K{i}(rb{i}(2,k),rb{i}(1,k))=S2b{i}(k);
                   end
                end
            end
    end
    for i = 1:Solution_no
      if(fitness(i) < GBestF)
         GBestF = fitness(i);
         GBestX = pop(i,:); 
         zbest=GBestX;
         fitnesszbest=GBestF;
      end 
    end      
    
    
end
%     for i=1:Solution_no
%     [~,~,fitness_new(i),~,~,~,~,~] = fit_ao(pop_new(i,:),Ir,x,y);
%     end
    %-------------------------------------------------------------------------------------
    if mod(t,100)==0
        display(['At iteration ', num2str(t), ' the best solution fitness is ', num2str(GBestF)]);
    end
    %排序更新
%    [fitness, index]= sort(fitness);%排序
%    for j = 1:Solution_no
%       pop(j,:) = pop(index(j),:);
%    end
   curve(t) = GBestF;  
 % curve(N,t) = GBestF;
end    
    %排序更新
    [fitness, index]= sort(fitness);%排序y
    for j = 1:Solution_no
       pop(j,:) = pop(index(j),:);
    end
Best_pos =GBestX;
Best_score = curve(end);
BEST(N)=curve(end);
[S2b,rb,~,Zb(N),Cb(N),Srb,Llb(N),LPb(N)] = fit_ao(GBestX,Ir,x,y);
% [S2b,rb,~,Zb,Cb,Srb,Llb,LPb] = fit_ao(GBestX,Ir,x,y);
%figure(3*N-2)
 figure(1)
% subplot(3,3,N)
plot(curve)
title(['适应度曲线 ' '终止次数=' num2str(M_Iter)]);
xlabel('进化代数');
ylabel('适应度')
box off
x(1)=GBestX(FJ+1);y(1)=GBestX(FJ+2);
%  figure(3*N-1)
 figure(2)
scatter(x(2:FJ+1),y(2:FJ+1),5,'k');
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
% figure(3*N)
 figure(3)
scatter(x(2:FJ+1),y(2:FJ+1),5,'k');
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
