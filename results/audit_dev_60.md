# 奖励误判抽查：dev 上 60 条“exec 判对、strict 判错”的 SQL

- 来源：原始模型在 dev（1034 题）上单轮贪心解码，exec 判对 596 条，其中 60 条在改动过内容的库上结果不一致，全部列在这里，没有挑选。
- 核对方式：由 AI（Claude）逐条对照题目、标准 SQL 和模型 SQL 给出判断，没有人工复核。
- 结论：50 条确实写错，10 条是题目有歧义或只差去重，没有发现判分程序的错误。
- 也就是说 strict 自己也有误差：约 1% 的题（10/1034）可能被判得过严，对所有模型一样。

| 编号 | 数据库 | 题目 | 判断 | 理由 |
|---|---|---|---|---|
| 0 | pets_1 | Find number of pets owned by students who are older than 20. | 写错 | 问宠物数量，数成了学生人数 |
| 1 | pets_1 | How many pets are owned by students that have an age greater than 20? | 写错 | 同 0 |
| 2 | pets_1 | Find the first name of students who have both cat and dog pets . | 写错 | 要求同一只宠物既是猫又是狗，结果永远为空 |
| 3 | pets_1 | What are the students' first names who have both cats and dogs as pets? | 写错 | 把“猫和狗都有”写成“猫或狗”，还多了一列 |
| 4 | car_1 | How many car models were produced by the maker with full name American Motor Company? | 写错 | 联表用错表，数的不是车型表 |
| 5 | car_1 | What is the number of car models created by the car maker American Motor Company? | 写错 | 同 4 |
| 6 | car_1 | What are the different years in which there were cars produced that weighed less than 4000 and also cars that weighted more than 3000 ? | 写错 | 两个条件之间该用 AND，写成 OR |
| 7 | car_1 | What is the maximum mpg of the cars that had 8 cylinders or that were produced before 1980 ? | 写错 | 漏掉“1980 年以前”这部分 |
| 8 | flight_2 | Which city and country is the Alton airport at? | 写错 | 查的是机场代码 ALTN，不是机场名 Alton |
| 9 | flight_2 | Give the city and country for the Alton airport. | 写错 | 联表和条件都不对 |
| 10 | flight_2 | How many flights depart from City Aberdeen? | 写错 | 数的是机场个数，不是航班数 |
| 11 | flight_2 | Return the number of flights departing from Aberdeen. | 写错 | 拿城市名去比机场代码 |
| 12 | flight_2 | How many flights depart from City 'Aberdeen' and have destination City 'Ashley'? | 写错 | 同 11 |
| 13 | flight_2 | How many 'United Airlines' flights go to Airport 'ASY'? | 写错 | 拿航空公司名去比编号 |
| 14 | flight_2 | Count the number of United Airlines flights arriving in ASY Airport. | 写错 | 联表用错列 |
| 15 | flight_2 | How many 'United Airlines' flights depart from Airport 'AHD'? | 写错 | 同 13 |
| 16 | flight_2 | Return the number of United Airlines flights leaving from AHD Airport. | 写错 | 同 14 |
| 17 | flight_2 | How many United Airlines flights go to City 'Aberdeen'? | 写错 | 联表用错列 |
| 18 | flight_2 | Count the number of United Airlines flights that arrive in Aberdeen. | 写错 | 同 17 |
| 19 | flight_2 | Which city has most number of arriving flights? | 写错 | 按机场统计，不是按城市统计 |
| 20 | flight_2 | Which city has the most frequent destination airport? | 有歧义 | 可读成“最常去的机场在哪个城市”，模型的写法也说得通 |
| 21 | flight_2 | Which city has most number of departing flights? | 写错 | 把出发写成到达，还多了一列 |
| 22 | flight_2 | What is the code of airport that has the highest number of flights? | 写错 | 只数到达，没数出发 |
| 23 | flight_2 | What is the airport code of the airport with the most flights? | 写错 | 同 22 |
| 24 | flight_2 | What is the code of airport that has fewest number of flights? | 写错 | 同 22 |
| 25 | flight_2 | Give the code of the airport with the least flights. | 写错 | 同 22 |
| 26 | flight_2 | Which airlines have a flight with source airport AHD? | 写错 | 拿机场代码去比城市 |
| 27 | flight_2 | Which airlines have a flight with destination airport AHD? | 写错 | 拿机场代码去比机场名 |
| 28 | flight_2 | Find all airlines that have flights from both airports 'APG' and 'CVO'. | 写错 | “从两地都有出发”写成“从 A 飞到 B” |
| 29 | flight_2 | Which airlines have departing flights from both APG and CVO airports? | 写错 | 同 28 |
| 30 | flight_2 | Find all airlines that have flights from airport 'CVO' but not from 'APG'. | 写错 | “有 A 没有 B”写成“从 A 飞到 B” |
| 31 | flight_2 | Which airlines have departures from CVO but not from APG airports? | 写错 | 同 30 |
| 32 | flight_2 | What are flight numbers of flights departing from Airport "APG"? | 写错 | 拿机场代码去比机场名 |
| 33 | flight_2 | Give the flight numbers of flights leaving from APG. | 写错 | 多了一列 |
| 34 | flight_2 | What are flight numbers of flights arriving at Airport "APG"? | 写错 | 同 32 |
| 35 | flight_2 | Give the flight numbers of flights landing at APG. | 写错 | 同 32 |
| 36 | flight_2 | What are flight numbers of flights departing from City "Aberdeen "? | 有歧义 | 只差去重：航班号重复时标准答案保留重复行 |
| 37 | flight_2 | Give the flight numbers of flights leaving from Aberdeen. | 写错 | 拿城市名去比机场代码，还多了一列 |
| 38 | flight_2 | What are flight numbers of flights arriving at City "Aberdeen"? | 有歧义 | 同 36，只差去重 |
| 39 | flight_2 | Give the flight numbers of flights arriving in Aberdeen. | 有歧义 | 同 36，只差去重 |
| 40 | flight_2 | How many flights land in Aberdeen or Abilene? | 写错 | 拿城市名去比机场代码 |
| 41 | employee_hire_evaluation | Find the cities that have more than one employee under age 30. | 写错 | 多余的联表，漏掉没有招聘记录的员工 |
| 42 | employee_hire_evaluation | What are the manager name and district of the shop that sells the largest number of products? | 写错 | 多余的联表 |
| 43 | cre_Doc_Template_Mgt | What are the different template type codes? | 有歧义 | “有哪些模板类型”：查类型表还是查模板表，题目没说清 |
| 44 | cre_Doc_Template_Mgt | Show all template type codes that are not used by any document. | 有歧义 | 同上：没有任何模板的类型算不算“没被使用” |
| 45 | cre_Doc_Template_Mgt | What are the codes of template types that are not used for any document? | 有歧义 | 同 44 |
| 46 | cre_Doc_Template_Mgt | Show paragraph details for paragraph with text 'Korea ' . | 写错 | 多余的联表 |
| 47 | museum_visit | What are the opening year and staff number of the museum named Plaza Museum? | 写错 | 多余的联表 |
| 48 | battle_death | What are the different ids and names of the battles that lost any 'Brig' type shipes? | 写错 | 用了模糊匹配，把别的船型也算进来 |
| 49 | tvshow | What are the countries that have cartoons on TV that were written by Todd Casey? | 有歧义 | 只差去重：模型去掉了重复国家，反而更合理 |
| 50 | voter_1 | Of all the contestants who got voted, what is the contestant number and name of the contestant who got least votes? | 写错 | 用最小投票编号代替最少票数 |
| 51 | network_1 | Show names of all high school students who do not have any friends. | 写错 | 多排除了一批人 |
| 52 | network_1 | What are the names of students who have no friends? | 写错 | 同 51 |
| 53 | network_1 | Show the ids of high schoolers who have friends and are also liked by someone else. | 写错 | 多加了条件 |
| 54 | network_1 | How many likes does Kyle have? | 有歧义 | “Kyle 有多少 like”：是他点的还是别人点给他的，题目没说清 |
| 55 | network_1 | Return the number of likes that the high schooler named Kyle has. | 有歧义 | 同 54 |
| 56 | dog_kennels | Which states have both owners and professionals living there? | 写错 | 多加了条件 |
| 57 | dog_kennels | Find the states where both owners and professionals live. | 写错 | 多加了条件 |
| 58 | dog_kennels | What is the description of the treatment type that costs the least money in total? | 写错 | 比的是单次费用，不是总费用 |
| 59 | dog_kennels | Give me the description of the treatment type whose total cost is the lowest. | 写错 | 同 58 |
